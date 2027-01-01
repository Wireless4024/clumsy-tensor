//! Worker ABI. Only complete frames and the final JSON cross into JavaScript.
use super::*;
use clumsy_runtime::BrowserTask;
use clumsy_tensor::mesh::{
    Exchange,
    PeerExchange,
    Underway,
};
use std::cell::RefCell;

#[link(wasm_import_module = "worker")]
unsafe extern "C" {
    safe fn schedule();
    fn post(data: *const u8, size: usize, trailer: *const u8, extra: usize) -> bool;
    fn read(data: *mut u8, size: usize);
    fn output(data: *const u8, size: usize, ok: bool);
}

type Session = BrowserTask<Result<Box<[State]>>>;
thread_local! {
    static TASK: RefCell<Option<Session>> = const { RefCell::new(None) };
    static PEER: RefCell<Option<Rc<PeerExchange>>> = const { RefCell::new(None) };
}

fn send(data: &[u8], trailer: &[u8]) -> Result<()> {
    // SAFETY: the host copies both slices synchronously and retains no pointers.
    let sent = unsafe { post(data.as_ptr(), data.len(), trailer.as_ptr(), trailer.len()) };
    ensure!(sent, "peer disconnected");
    Ok(())
}

fn report(text: &str, ok: bool) {
    // SAFETY: the host decodes the borrowed bytes before returning.
    unsafe { output(text.as_ptr(), text.len(), ok) };
}

// SAFETY: the example owns the mesh_* exports and their scalar ABI.
#[unsafe(no_mangle)]
pub extern "C" fn mesh_start(replica: i32) {
    let peer = (replica >= 0).then(|| PeerExchange::new(replica as u32, send).expect("replica 0 or 1"));
    PEER.set(peer.clone());
    let job = async move {
        let world = match peer {
            None => World::enter(MeshShape::new(2, 1, 1)?, &Device::Cpu).await?,
            Some(peer) => World::pair(peer),
        };
        // Also wake a waiting peer if setup or binding fails between exchanges.
        let session = Underway::new(world.exchange());
        session.end(train(world).await)
    };
    TASK.set(Some(BrowserTask::start(job, schedule)));
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_receive(size: usize) {
    let mut data = vec![0u8; size];
    // SAFETY: the import fills only this live, exclusively borrowed slice.
    unsafe { read(data.as_mut_ptr(), size) };
    if let Err(error) = PEER.with_borrow(|peer| peer.as_ref().expect("connected").deliver(data)) {
        report(&format!("{error:#}"), false);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_disconnect() {
    PEER.with_borrow(|peer| peer.as_ref().expect("connected").poison("peer disconnected"));
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_turn() {
    let done = TASK.with_borrow_mut(|task| task.as_mut().expect("started").turn());
    if let Some(result) = done {
        match result {
            Ok(states) => report(&serde_json::to_string(&states).expect("serializable state"), true),
            Err(error) => report(&format!("{error:#}"), false),
        }
    }
}
