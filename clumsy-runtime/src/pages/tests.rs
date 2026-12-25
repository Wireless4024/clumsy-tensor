use super::*;
use crate::topology::Topology;
use std::io;

/// The memory nodes this process may put pages on: allowed, and with memory.
fn usable_nodes() -> Vec<u32> {
    let topology = Topology::snapshot();
    topology
        .memory_nodes
        .iter()
        .filter(|node| node.bytes != Some(0))
        .map(|node| node.id)
        .filter(|id| {
            topology
                .allowed_memory_nodes
                .as_ref()
                .is_none_or(|allowed| allowed.contains(id))
        })
        .collect()
}

/// Whether the kernel took a call that a sandbox may deny. What it denies is told as a
/// denial; any other failure fails the test that asked.
fn allowed<T>(asked: io::Result<T>) -> bool {
    match asked {
        Ok(_) => true,
        Err(denied) => {
            assert_eq!(denied.kind(), io::ErrorKind::PermissionDenied, "{denied}");
            false
        }
    }
}

/// Whether the kernel lets this process place a block.
fn may_place() -> bool {
    usable_nodes()
        .first()
        .is_none_or(|&node| allowed(Pages::map(page_size(), 1, PagePolicy::Bind, &[node])))
}

/// Whether the kernel lets a thread read its memory policy and set it: asked by setting
/// the policy the thread already runs under.
fn may_bind() -> bool {
    allowed(ThreadPolicy::current().and_then(|now| now.apply()))
}

/// Whether the kernel tells this process which memory node a page of its own is on. A
/// sandbox may deny that and still let a block be placed.
fn may_see() -> bool {
    let written = 1u8;
    allowed(residency(&raw const written, 1))
}

fn write_every_page(pages: &Pages) {
    for offset in (0..pages.bytes()).step_by(page_size()) {
        // SAFETY: the offset is inside the mapping, which nothing else uses.
        unsafe { pages.as_ptr().add(offset).write(1) };
    }
}

#[test]
fn a_block_is_whole_zeroed_pages_at_its_alignment() {
    let page = page_size();
    let pages = Pages::map(3 * page + 1, 64, PagePolicy::FirstTouch, &[]).unwrap();
    assert_eq!(pages.bytes(), 4 * page);
    assert!(pages.as_ptr().addr().is_multiple_of(page));
    // SAFETY: the mapping is readable for its whole length and unshared.
    let bytes = unsafe { core::slice::from_raw_parts(pages.as_ptr(), pages.bytes()) };
    assert!(bytes.iter().all(|&byte| byte == 0));

    // A stronger alignment keeps the size and gives the slack back.
    let wide = Pages::map(page, 64 * page, PagePolicy::FirstTouch, &[]).unwrap();
    assert!(wide.as_ptr().addr().is_multiple_of(64 * page));
    assert_eq!(wide.bytes(), page);
    write_every_page(&wide);

    // Any size that rounds to the same pages takes the mapping back.
    let pointer = wide.into_raw();
    // SAFETY: `pointer` came from `into_raw` on a mapping of one page.
    let back = unsafe { Pages::from_raw(pointer, 1) };
    assert_eq!((back.as_ptr(), back.bytes()), (pointer.as_ptr(), page));
}

#[test]
fn a_page_has_a_node_once_it_is_written() {
    let page = page_size();
    let pages = Pages::map(4 * page, page, PagePolicy::FirstTouch, &[]).unwrap();
    // A range of no bytes touches no page, and the kernel is not asked about it.
    assert!(residency(pages.as_ptr(), 0).unwrap().is_empty());
    if !may_see() {
        return;
    }
    assert_eq!(*residency(pages.as_ptr(), pages.bytes()).unwrap(), [None; 4]);
    // SAFETY: the offset is inside the mapping.
    unsafe { pages.as_ptr().add(2 * page + 5).write(1) };
    let seen = residency(pages.as_ptr(), pages.bytes()).unwrap();
    assert!(seen[2].is_some(), "{seen:?}");
    assert_eq!([seen[0], seen[1], seen[3]], [None; 3]);

    // A range is the pages it touches, whole or not.
    assert_eq!(
        *residency(pages.as_ptr().wrapping_add(2 * page + 1), 1).unwrap(),
        [seen[2]]
    );
    assert_eq!(
        *residency(pages.as_ptr().wrapping_add(2 * page - 1), 2).unwrap(),
        [None, seen[2]]
    );
}

#[test]
fn a_bound_block_lands_on_its_node_whichever_thread_writes_it() {
    // With two nodes the writing thread is local to one at most, so the
    // other shows that the policy placed the pages and the first write did not.
    if !may_place() {
        return;
    }
    // A kernel that describes no node is asked nothing about one.
    let nodes = usable_nodes();
    let see = !nodes.is_empty() && may_see();
    for node in nodes {
        let pages = Pages::map(64 * page_size(), 1, PagePolicy::Bind, &[node]).unwrap();
        assert_eq!(
            placement(pages.as_ptr()).unwrap(),
            PagePlacement {
                policy: PagePolicy::Bind,
                nodes: [node].into(),
            }
        );
        write_every_page(&pages);
        if see {
            let seen = residency(pages.as_ptr(), pages.bytes()).unwrap();
            assert!(seen.iter().all(|&seen| seen == Some(node)), "node {node}: {seen:?}");
        }
    }
}

#[test]
fn a_thread_bound_to_a_node_first_writes_its_pages_there() {
    // A kernel that describes no node is asked nothing about one. Elsewhere the policy
    // applies and comes back wherever a thread may set one, and where the pages went is
    // shown only where the kernel tells it.
    let nodes = usable_nodes();
    let nodes = if nodes.is_empty() || may_bind() {
        nodes
    } else {
        Vec::new()
    };
    let see = !nodes.is_empty() && may_see();
    for node in nodes {
        // A thread of its own: the policy is the thread's, and no other test runs under it.
        let bound = move || {
            let before = ThreadPolicy::current().unwrap();
            let bound = ThreadPolicy::bound_to(&[node]).unwrap();
            bound.apply().unwrap();
            assert_eq!(ThreadPolicy::current().unwrap(), bound);
            // The block asks for nothing, so the thread's policy places its pages.
            let pages = Pages::map(64 * page_size(), 1, PagePolicy::FirstTouch, &[]).unwrap();
            write_every_page(&pages);
            if see {
                let seen = residency(pages.as_ptr(), pages.bytes()).unwrap();
                assert!(seen.iter().all(|&seen| seen == Some(node)), "node {node}: {seen:?}");
            }
            before.apply().unwrap();
            assert_eq!(ThreadPolicy::current().unwrap(), before);
        };
        std::thread::spawn(bound).join().unwrap();
    }
    assert_eq!(
        ThreadPolicy::bound_to(&[]).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn a_preferred_block_keeps_every_node_it_prefers() {
    let nodes = usable_nodes();
    let Some(&first) = nodes.first() else {
        return;
    };
    if !may_place() {
        return;
    }
    let one = Pages::map(page_size(), 1, PagePolicy::Prefer, &[first]).unwrap();
    assert_eq!(
        placement(one.as_ptr()).unwrap(),
        PagePlacement {
            policy: PagePolicy::Prefer,
            nodes: [first].into(),
        }
    );
    if nodes.len() > 1 {
        let many = Pages::map(page_size(), 1, PagePolicy::Prefer, &nodes).unwrap();
        assert_eq!(
            placement(many.as_ptr()).unwrap(),
            PagePlacement {
                policy: PagePolicy::Prefer,
                nodes: nodes.into(),
            }
        );
    }
}

#[test]
fn what_cannot_be_mapped_or_placed_is_refused() {
    let refused = |result: io::Result<Pages>| result.unwrap_err().kind();
    let page = page_size();
    assert_eq!(
        refused(Pages::map(0, 1, PagePolicy::FirstTouch, &[])),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(Pages::map(page, 3, PagePolicy::FirstTouch, &[])),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(Pages::map(usize::MAX, 1, PagePolicy::FirstTouch, &[])),
        io::ErrorKind::InvalidInput
    );
    // A placement names its nodes, and the kernel has to know them.
    assert_eq!(
        refused(Pages::map(page, 1, PagePolicy::Bind, &[])),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(Pages::map(page, 1, PagePolicy::Bind, &[1024])),
        io::ErrorKind::InvalidInput
    );
    let absent = (0..1024).rev().find(|node| !usable_nodes().contains(node)).unwrap();
    assert!(Pages::map(page, 1, PagePolicy::Bind, &[absent]).is_err());
}
