// One Wasm instance. MessageChannel and WebSocket both carry complete binary messages.
self.onmessage = async ({data: {module, replica, port}}) => {
    const turns = new MessageChannel();
    const decoder = new TextDecoder();
    let socket, incoming;
    let sent = 0, received = 0;
    const bytes = (ptr, size) => new Uint8Array(mesh.memory.buffer, ptr, size);
    const {exports: mesh} = await WebAssembly.instantiate(module, {worker: {
        schedule: () => turns.port2.postMessage(null),
        post(ptr, size, trailer, extra) {
            const frame = new Uint8Array(size + extra);
            frame.set(bytes(ptr, size));
            frame.set(bytes(trailer, extra), size);
            if (frame.at(-1) === 0) sent++; // Count tensor payloads, not control messages.
            if (port) {
                port.postMessage(frame.buffer, [frame.buffer]);
                return frame.byteLength === 0;
            }
            if (socket?.readyState !== WebSocket.OPEN) return false;
            socket.send(frame);
            return true;
        },
        read(ptr, size) { bytes(ptr, size).set(incoming); },
        output(ptr, size, ok) {
            const text = decoder.decode(bytes(ptr, size));
            const report = () => postMessage(ok ? {states: JSON.parse(text), sent, received} : {error: text});
            if (!socket || socket.readyState === WebSocket.CLOSED) return report();
            socket.onclose = report;
            socket.close(ok ? 1000 : 4000);
        },
    }});
    turns.port1.onmessage = () => mesh.mesh_turn();
    function receive({data}) {
        incoming = new Uint8Array(data);
        if (incoming.at(-1) === 0) received++;
        mesh.mesh_receive(incoming.byteLength);
        incoming = null;
    }
    if (port) port.onmessage = receive;
    if (replica < 0 || port) {
        mesh.mesh_start(replica);
    } else {
        socket = new WebSocket(`ws://${location.host}/relay/${replica}`);
        socket.binaryType = 'arraybuffer';
        socket.onclose = () => postMessage({error: 'Could not connect to the relay'});
        socket.onopen = () => {
            mesh.mesh_start(replica);
            socket.onclose = () => mesh.mesh_disconnect();
        };
        socket.onmessage = receive;
    }
};
self.onunhandledrejection = event => postMessage({error: String(event.reason)});
