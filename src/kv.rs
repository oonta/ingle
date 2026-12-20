use candle_core::{DType, Device, Tensor};

/// Tokens stored in one KV block. Version 1 fixes this size.
pub const BLOCK_SIZE: usize = 16;

/// Element size of one f16 key or value.
const ELEMENT_SIZE: usize = 2;

/// How many blocks fit in `pool_bytes`. `None` when the shape yields zero blocks.
pub fn block_count(pool_bytes: u64, layers: u32, kv_heads: u32, head_dim: u32) -> Option<usize> {
    let per_block = u64::from(layers)
        .checked_mul(u64::from(kv_heads))?
        .checked_mul(u64::from(head_dim))?
        .checked_mul(ELEMENT_SIZE as u64)?
        .checked_mul(2)?
        .checked_mul(BLOCK_SIZE as u64)?;
    if per_block == 0 {
        return None;
    }
    let blocks = pool_bytes / per_block;
    usize::try_from(blocks).ok().filter(|count| *count > 0)
}

/// Identifier of one block in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(u32);

impl BlockId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Blocks created once. The scheduler is the only writer.
pub struct Pool {
    blocks: usize,
    free: Vec<BlockId>,
    taken: Vec<bool>,
}

impl Pool {
    /// `None` when `blocks` is 0. A live pool cannot start empty.
    pub fn new(blocks: usize) -> Option<Self> {
        if blocks == 0 {
            return None;
        }
        let mut free = Vec::with_capacity(blocks);
        for index in (0..blocks).rev() {
            free.push(BlockId(u32::try_from(index).ok()?));
        }
        Some(Self {
            blocks,
            free,
            taken: vec![false; blocks],
        })
    }

    pub fn block_count(&self) -> usize {
        self.blocks
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn allocate(&mut self) -> Option<BlockId> {
        let id = self.free.pop()?;
        self.taken[id.index()] = true;
        Some(id)
    }

    /// Returns the block to the freelist. A free id, or an id outside the pool, is left unchanged.
    pub fn free(&mut self, id: BlockId) -> bool {
        let index = id.index();
        if index >= self.blocks || !self.taken[index] {
            return false;
        }
        self.taken[index] = false;
        self.free.push(id);
        true
    }
}

/// Fixed f16 key and value storage. One slot holds one token of one layer.
pub struct KvStore {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    slots: usize,
}

impl KvStore {
    /// `None` when `blocks` is 0 or the tensors cannot be allocated.
    pub fn new(
        blocks: usize,
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Option<Self> {
        if blocks == 0 || layers == 0 || kv_heads == 0 || head_dim == 0 {
            return None;
        }
        let slots = blocks.checked_mul(BLOCK_SIZE)?;
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(Tensor::zeros((slots, kv_heads, head_dim), DType::F16, device).ok()?);
            values.push(Tensor::zeros((slots, kv_heads, head_dim), DType::F16, device).ok()?);
        }
        Some(Self {
            keys,
            values,
            slots,
        })
    }

    /// Writes one token. `key` and `value` are `(kv_heads, head_dim)`.
    pub fn write(
        &self,
        layer: usize,
        slot: usize,
        key: &Tensor,
        value: &Tensor,
    ) -> candle_core::Result<()> {
        if layer >= self.keys.len() || slot >= self.slots {
            candle_core::bail!("kv slot is outside the pool");
        }
        let key = key
            .to_dtype(DType::F16)?
            .reshape((1, key.dim(0)?, key.dim(1)?))?
            .contiguous()?;
        let value = value
            .to_dtype(DType::F16)?
            .reshape((1, value.dim(0)?, value.dim(1)?))?
            .contiguous()?;
        self.keys[layer].slice_set(&key, 0, slot)?;
        self.values[layer].slice_set(&value, 0, slot)?;
        Ok(())
    }

    /// Reads the listed slots in order. Shape is `(slots, kv_heads, head_dim)`.
    pub fn read(&self, layer: usize, slots: &[u32]) -> candle_core::Result<(Tensor, Tensor)> {
        if layer >= self.keys.len() {
            candle_core::bail!("kv layer is outside the pool");
        }
        let index = Tensor::new(slots, self.keys[layer].device())?;
        let keys = self.keys[layer].index_select(&index, 0)?;
        let values = self.values[layer].index_select(&index, 0)?;
        Ok((keys, values))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{BlockId, Pool};

    fn take_all(pool: &mut Pool) -> Vec<BlockId> {
        let mut held = Vec::new();
        while let Some(id) = pool.allocate() {
            held.push(id);
        }
        held
    }

    fn unique(ids: &[BlockId]) -> bool {
        let set: HashSet<_> = ids.iter().copied().collect();
        set.len() == ids.len()
    }

    #[test]
    fn a_pool_of_2048_mib_fits_the_tinyllama_shape() {
        // layers 22, kv heads 4, head dim 64, f16 key and value, block 16.
        let bytes = 2048u64 * 1024 * 1024;
        assert_eq!(super::block_count(bytes, 22, 4, 64), Some(5957));
    }

    #[test]
    fn a_pool_smaller_than_one_block_is_rejected() {
        assert_eq!(super::block_count(1, 22, 4, 64), None);
    }

    #[test]
    fn a_write_to_one_slot_leaves_the_other_slot() {
        let store = super::KvStore::new(2, 1, 1, 2, &candle_core::Device::Cpu).expect("store");
        let first_k = candle_core::Tensor::new(&[1f32, 2.], &candle_core::Device::Cpu)
            .unwrap()
            .reshape((1, 2))
            .unwrap();
        let first_v = candle_core::Tensor::new(&[3f32, 4.], &candle_core::Device::Cpu)
            .unwrap()
            .reshape((1, 2))
            .unwrap();
        let second_k = candle_core::Tensor::new(&[5f32, 6.], &candle_core::Device::Cpu)
            .unwrap()
            .reshape((1, 2))
            .unwrap();
        let second_v = candle_core::Tensor::new(&[7f32, 8.], &candle_core::Device::Cpu)
            .unwrap()
            .reshape((1, 2))
            .unwrap();
        store.write(0, 0, &first_k, &first_v).unwrap();
        store.write(0, 16, &second_k, &second_v).unwrap();
        let (keys, values) = store.read(0, &[0, 16]).unwrap();
        assert_eq!(
            keys.to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1., 2., 5., 6.]
        );
        assert_eq!(
            values
                .to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![3., 4., 7., 8.]
        );
        let (again, _) = store.read(0, &[0]).unwrap();
        assert_eq!(
            again
                .to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1., 2.]
        );
    }

    #[test]
    fn a_zero_block_pool_is_rejected() {
        assert!(Pool::new(0).is_none());
    }

    #[test]
    fn every_block_is_handed_out_once() {
        let mut pool = Pool::new(8).expect("pool");
        assert_eq!(pool.block_count(), 8);
        assert_eq!(pool.free_count(), 8);
        let held = take_all(&mut pool);
        assert_eq!(held.len(), 8);
        assert!(unique(&held));
        assert_eq!(pool.free_count(), 0);
        assert!(pool.allocate().is_none());
    }

    #[test]
    fn returned_blocks_are_handed_out_again_without_duplicates_or_losses() {
        let mut pool = Pool::new(8).expect("pool");
        let held = take_all(&mut pool);
        assert_eq!(held.len(), 8);
        for id in held.iter().step_by(2) {
            assert!(pool.free(*id));
        }
        assert_eq!(pool.free_count(), 4);
        let again = take_all(&mut pool);
        assert_eq!(again.len(), 4);
        assert!(unique(&again));
        let still_held: HashSet<_> = held.iter().skip(1).step_by(2).copied().collect();
        for id in &again {
            assert!(!still_held.contains(id));
        }
        let mut seen: HashSet<_> = still_held;
        for id in again {
            assert!(seen.insert(id));
        }
        assert_eq!(seen.len(), 8);
        assert!(pool.allocate().is_none());
    }

    #[test]
    fn a_thousand_full_cycles_lose_no_blocks() {
        let mut pool = Pool::new(8).expect("pool");
        let first = take_all(&mut pool);
        assert_eq!(first.len(), 8);
        assert!(unique(&first));
        for id in &first {
            assert!(pool.free(*id));
        }
        for _ in 0..1000 {
            let held = take_all(&mut pool);
            assert_eq!(held.len(), 8);
            assert!(unique(&held));
            assert_eq!(pool.free_count(), 0);
            for id in held {
                assert!(pool.free(id));
            }
            assert_eq!(pool.free_count(), 8);
        }
    }

    #[test]
    fn a_double_free_does_not_duplicate_an_id() {
        let mut pool = Pool::new(2).expect("pool");
        let id = pool.allocate().expect("block");
        assert!(pool.free(id));
        assert!(!pool.free(id));
        assert_eq!(pool.free_count(), 2);
        let held = take_all(&mut pool);
        assert_eq!(held.len(), 2);
        assert!(unique(&held));
    }
}
