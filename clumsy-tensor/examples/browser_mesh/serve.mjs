// A loopback host for one pair, not a general-purpose WebSocket server.
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {createReadStream} from 'node:fs';
import {createServer} from 'node:http';

const files = new Map([
    ['/', ['index.html', 'text/html; charset=utf-8']],
    ['/worker.js', ['worker.js', 'text/javascript']],
    ['/browser_mesh.wasm', ['../../../target/wasm32-unknown-unknown/debug/examples/browser_mesh.wasm', 'application/wasm']],
]);
const server = createServer((request, response) => {
    const file = files.get(request.url.split('?')[0]);
    if (!file || request.method !== 'GET') return response.writeHead(404).end();
    response.setHeader('Content-Type', file[1]);
    const stream = createReadStream(new URL(file[0], import.meta.url));
    stream.on('error', () => response.writeHead(404).end('Build browser_mesh.wasm first'));
    response.on('close', () => stream.destroy());
    stream.pipe(response);
});

// The fixture needs only masked, unfragmented binary frames up to 65535 bytes
// and a close handshake. A TCP read can split a frame or contain several.
function connect(peer, other) {
    const {socket, key} = peer;
    const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    socket.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n' +
        `Sec-WebSocket-Accept: ${accept}\r\n\r\n`);
    let buffer = Buffer.alloc(0);
    socket.on('data', chunk => {
        buffer = Buffer.concat([buffer, chunk]);
        while (buffer.length >= 2) {
            const opcode = buffer[0], length = buffer[1] & 127;
            if (!(buffer[1] & 128) || length === 127 || ![0x82, 0x88].includes(opcode)) return socket.destroy();
            const header = length === 126 ? 4 : 2;
            if (buffer.length < header + 4) return;
            const size = length === 126 ? buffer.readUInt16BE(2) : length;
            const end = header + 4 + size;
            if (buffer.length < end) return;
            const frame = Buffer.alloc(header + size);
            buffer.copy(frame, 0, 0, header);
            frame[1] = length;
            for (let i = 0; i < size; i++) frame[header + i] = buffer[header + 4 + i] ^ buffer[header + i % 4];
            buffer = buffer.subarray(end);
            if (opcode === 0x88) {
                peer.finished = size >= 2 && frame.readUInt16BE(header) === 1000;
                return socket.end(frame);
            }
            if (other.finished) return socket.destroy();
            other.socket.write(frame);
        }
    });
}

const peers = [null, null];
server.on('upgrade', ({url, headers}, socket, head) => {
    const match = /^\/relay\/([01])$/.exec(url);
    const key = headers['sec-websocket-key'];
    if (!match || headers.origin !== origin || !key || head.length || peers[match[1]]) return socket.destroy();
    const id = Number(match[1]);
    const peer = peers[id] = {socket, key};
    socket.on('error', () => socket.destroy());
    socket.on('close', () => {
        const other = peers[1 - id];
        if (!peer.finished) other?.socket.destroy();
        if (!other || other.closed) peers.fill(null);
        peer.closed = true;
    });
    // Open both sockets together so no peer needs to buffer for a missing one.
    if (peers[1 - id]) peers.forEach((p, i) => connect(p, peers[1 - i]));
});

server.listen(0, '127.0.0.1');
await once(server, 'listening');
const origin = `http://127.0.0.1:${server.address().port}`;
console.log(origin);
if (process.argv[2]) {
    try {
        const {check} = await import('./check.mjs');
        await check(origin, process.argv[2]);
    } finally {
        for (const peer of peers) peer?.socket.destroy();
        server.close();
    }
}
