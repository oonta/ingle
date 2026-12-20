/// Tokens stored in one KV block. Version 1 fixes this size.
pub const BLOCK_SIZE: usize = 16;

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
