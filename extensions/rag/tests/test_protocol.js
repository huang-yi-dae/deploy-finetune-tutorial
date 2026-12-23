const test = require('node:test');
const assert = require('node:assert/strict');

const { ProtocolError, createParser, parseChunks } = require('../web/protocol.js');

const REQUEST = 'req-1';
const encoder = new TextEncoder();

function frame(seq, event, payload, extra = {}) {
  const record = {
    request_id: REQUEST,
    seq,
    event,
    elapsed_ms: seq * 10,
    payload,
    ...extra,
  };
  return 'id: ' + seq + '\nevent: ' + event + '\ndata: ' + JSON.stringify(record) + '\n\n';
}

function collect(chunks) {
  const records = [];
  parseChunks(chunks, REQUEST, record => records.push(record));
  return records;
}

test('正常帧按序回调，跨 chunk 切分也能拼回', () => {
  const text = frame(1, 'request.started', { a: 1 }) + frame(2, 'response.delta', { text: '甲' });
  const bytes = encoder.encode(text);
  const records = collect([bytes.slice(0, 7), bytes.slice(7, 25), bytes.slice(25)]);
  assert.deepEqual(records.map(r => r.seq), [1, 2]);
  assert.equal(records[1].payload.text, '甲');
});

test('CRLF 行尾与 BOM 也能解析', () => {
  const text = '\uFEFF' + frame(1, 'request.started', {}).replace(/\n/g, '\r\n');
  assert.deepEqual(collect([encoder.encode(text)]).map(r => r.seq), [1]);
});

test('seq 跳号立即报错', () => {
  const text = frame(1, 'request.started', {}) + frame(3, 'response.delta', { text: 'x' });
  assert.throws(() => collect([encoder.encode(text)]), /seq 缺号/);
});

test('重复 seq 被忽略而不是报错', () => {
  const text = frame(1, 'request.started', {}) + frame(1, 'request.started', {});
  assert.equal(collect([encoder.encode(text)]).length, 1);
});

test('id 与 seq 不一致时报错', () => {
  const text = frame(1, 'request.started', {}).replace('id: 1', 'id: 9');
  assert.throws(() => collect([encoder.encode(text)]), /id 与 seq 不一致/);
});

test('事件名与 data.event 不一致时报错', () => {
  const text = frame(1, 'request.started', {}).replace('event: request.started\n', 'event: response.delta\n');
  assert.throws(() => collect([encoder.encode(text)]), /event 字段与事件名不一致/);
});

test('别的 request_id 直接丢弃', () => {
  const other = frame(1, 'request.started', {}).replace(REQUEST, 'req-2');
  assert.deepEqual(collect([encoder.encode(other)]), []);
});

test('缺 event 或 data、非法 JSON、非对象都报错', () => {
  assert.throws(() => collect([encoder.encode('id: 1\ndata: {}\n\n')]), /缺少 event 或 data/);
  assert.throws(() => collect([encoder.encode('event: request.started\ndata: not-json\n\n')]), /不是合法 JSON/);
  assert.throws(() => collect([encoder.encode('event: request.started\ndata: [1,2]\n\n')]), /不是对象/);
});

test('payload 缺失或非对象、elapsed_ms 非数字都报错', () => {
  const badPayload = JSON.stringify({ request_id: REQUEST, seq: 1, event: 'request.started', elapsed_ms: 1 });
  assert.throws(
    () => collect([encoder.encode('event: request.started\ndata: ' + badPayload + '\n\n')]),
    /payload 非法/
  );
  const noElapsed = JSON.stringify({ request_id: REQUEST, seq: 1, event: 'request.started', payload: {} });
  assert.throws(
    () => collect([encoder.encode('event: request.started\ndata: ' + noElapsed + '\n\n')]),
    /elapsed_ms 非法/
  );
});

test('流结束时残留未闭合帧要报错', () => {
  assert.throws(
    () => collect([encoder.encode('event: request.started\ndata: {}')]),
    /没有以空行结束/
  );
});

test('注释行与无冒号行被忽略', () => {
  const text = ': heartbeat\n\n' + 'garbage-line\n' + frame(1, 'request.started', {});
  assert.deepEqual(collect([encoder.encode(text)]).map(r => r.seq), [1]);
});

test('ProtocolError 是具名错误，便于页面映射成 PROTOCOL_ERROR', () => {
  try {
    collect([encoder.encode('event: request.started\n\n')]);
  } catch (error) {
    assert.ok(error instanceof ProtocolError);
    assert.equal(error.name, 'Error');
    return;
  }
  assert.fail('应当抛出 ProtocolError');
});

test('createParser 可逐步喂数据并保留序号状态', () => {
  const records = [];
  const parser = createParser(REQUEST, record => records.push(record));
  parser.feed(encoder.encode(frame(1, 'request.started', {})));
  parser.feed(encoder.encode(frame(2, 'response.completed', { text: '完' })));
  parser.finish();
  assert.deepEqual(records.map(r => r.seq), [1, 2]);
});
