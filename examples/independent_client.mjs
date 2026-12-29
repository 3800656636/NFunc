// Standalone NFunc v1 caller. Only Node.js built-ins. No Python, SDK or ROS imports.
// Set NFUNC_PORT and NFUNC_TOKEN to the local broker's private connection settings.
import net from 'node:net';
import {createHash, createHmac, randomBytes, timingSafeEqual} from 'node:crypto';

const sha256 = text => createHash('sha256').update(text, 'utf8').digest('hex');
const MAX_FRAME = 16 * 1024 * 1024;

// Contract keys and identifiers are ASCII in this example.
function ordered(value) {
  if (Array.isArray(value)) return value.map(ordered);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.keys(value).sort().map(k => [k, ordered(value[k])]));
}

function findModel(services) {
  const matches = Object.entries(services).filter(([address, s]) =>
    address.startsWith('/nfunc/1/') && s.name === 'hinge.will_tip' &&
    s.provider === 'B' && s.version === '1.0.0');
  if (matches.length !== 1) throw new Error('Expected exactly one hinge.will_tip B 1.0.0');
  const [address, {provider, description, ...contract}] = matches[0];
  const fingerprint = sha256(JSON.stringify(ordered(contract)));
  // Pin the known interface. Changes to tensor axes, units or effects must not pass.
  if (fingerprint !== 'afeaabec7d931e071dc646fdf02d6ec6905639e0394e422ec91361798c5c047c')
    throw new Error('Unexpected function contract');
  const key = [contract.name, provider, contract.version, fingerprint];
  if (address !== '/nfunc/1/' + sha256(JSON.stringify(key)))
    throw new Error('Unexpected service address');
  return address;
}

function readTip(result) {
  const x = result.tip;
  if (Object.keys(result).length !== 1 || x?.['$nfunc.array'] !== '|b1' ||
      JSON.stringify(x.shape) !== '[2]' || typeof x.data !== 'string')
    throw new Error('Expected a bool[2] tensor');
  const data = Buffer.from(x.data, 'base64');
  if (data.length !== 2 || data.toString('base64') !== x.data || data.some(b => b > 1))
    throw new Error('Invalid boolean tensor payload');
  return {tip: Array.from(data, Boolean)};
}

async function* frames(socket) {
  let pending = Buffer.alloc(0);
  for await (const chunk of socket) {
    pending = Buffer.concat([pending, chunk]);
    while (pending.length >= 4) {
      const n = pending.readUInt32BE(0);
      if (!n || n > MAX_FRAME) throw new Error('Invalid frame size');
      if (pending.length < n + 4) break;
      yield JSON.parse(pending.toString('utf8', 4, n + 4));
      pending = pending.subarray(n + 4);
    }
  }
}

async function run() {
  const port = Number(process.env.NFUNC_PORT);
  const token = process.env.NFUNC_TOKEN;
  if (!token || !Number.isInteger(port) || port < 1 || port > 65535)
    throw new Error('Provide NFUNC_PORT and NFUNC_TOKEN');
  const socket = net.createConnection({host: '127.0.0.1', port});
  const deadline = setTimeout(() => socket.destroy(new Error('Deadline exceeded')), 10000);
  const incoming = frames(socket);
  const receive = async () => {
    const {value: msg, done} = await incoming.next();
    if (done) throw new Error('Broker disconnected');
    if (msg.error || msg.remote || msg.cancelled)
      throw new Error(String(msg.error || msg.remote || 'Cancelled'));
    return msg;
  };
  const send = value => {
    const data = Buffer.from(JSON.stringify(value));
    const header = Buffer.alloc(4);
    header.writeUInt32BE(data.length);
    socket.write(Buffer.concat([header, data]));
  };
  const request = async (op, extra = {}) => {
    const id = randomBytes(16).toString('hex');
    send({op, id, ...extra});
    const msg = await receive();
    if (msg.kind !== 'reply' || msg.id !== id) throw new Error('Unexpected reply');
    return msg.value;
  };
  try {
    const {left} = await receive();
    if (!/^[0-9a-f]{64}$/.test(left)) throw new Error('Invalid broker challenge');
    const name = 'js_' + randomBytes(8).toString('hex');
    const right = randomBytes(32).toString('hex');
    const proof = role => createHmac('sha256', token)
      .update(JSON.stringify({v: 1, role, name, left, right})).digest('hex');
    send({node: name, right, proof: proof('client')});
    const welcome = await receive();
    if (typeof welcome.proof !== 'string' || !/^[0-9a-f]{64}$/.test(welcome.proof) ||
        !timingSafeEqual(Buffer.from(proof('broker')), Buffer.from(welcome.proof)))
      throw new Error('Broker identity check failed');
    const service = findModel(await request('list', {type: 'service'}));
    const body = [1, 0.3, 0.15, 0.8, 1, 0.15];
    const inputs = {body: [body, body], force: [3, 7]};
    const result = readTip(await request('invoke', {type: 'service', name: service, inputs}));
    await request('bye');
    console.log(JSON.stringify(result));
  } finally {
    clearTimeout(deadline);
    socket.destroy();
  }
}

run().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
