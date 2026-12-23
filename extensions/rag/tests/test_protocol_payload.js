const test = require('node:test');
const assert = require('node:assert/strict');

const { ProtocolError, assertPayload } = require('../web/protocol.js');

const VALID = {
  'request.started': {
    model: 'base', model_name: 'qwen3:0.6b', model_digest: 'digest',
    rag_enabled: true, index_version: 'sha256:abc',
  },
  'retrieval.started': { query: '当前提问：\n你好' },
  'topics.ranked': { topics: [], selected_topic_ids: [] },
  'items.ranked': { items: [], selected_topic_ids: [] },
  'memory.selected': { selected_ids: [], decisions: [], context: '', retrieval_ms: 12 },
  'retrieval.skipped': { reason: 'rag_disabled' },
  'response.started': { model_name: 'qwen3:0.6b', model_digest: 'digest' },
  'response.delta': { text: '甲' },
  'response.completed': {
    text: '甲。', segments: ['甲。'], done_reason: 'stop', generation_ms: 120, removed_turns: 0,
  },
  'request.completed': { total_ms: 300, log_saved: true, log_error: null },
  'request.error': { code: 'EMPTY_REPLY', stage: 'generation', message: '空回复', retryable: false },
};

function withField(event, patch) {
  return { ...VALID[event], ...patch };
}

test('每个事件的有效载荷都能通过', () => {
  for (const [event, payload] of Object.entries(VALID)) {
    assert.doesNotThrow(() => assertPayload(event, payload), event);
  }
});

test('可空字段接受 null 与缺省', () => {
  assert.doesNotThrow(() => assertPayload('request.started', withField('request.started', { index_version: null })));
  assert.doesNotThrow(() => assertPayload('response.started', withField('response.started', { model_digest: null })));
  assert.doesNotThrow(() => assertPayload('request.completed', { total_ms: 1, log_saved: false }));
  assert.doesNotThrow(() => assertPayload('memory.selected', { selected_ids: [], decisions: [], context: '' }));
});

test('多出未知字段不影响校验', () => {
  assert.doesNotThrow(() => assertPayload('response.delta', { text: '甲', extra: 1 }));
});

test('类型错误会被指出具体字段', () => {
  const cases = [
    ['request.started', { rag_enabled: 'yes' }, /request\.started\.rag_enabled 应为布尔值/],
    ['request.started', { model: '' }, /model 应为非空字符串/],
    ['retrieval.started', { query: 1 }, /retrieval\.started\.query 应为字符串/],
    ['topics.ranked', { topics: 'none' }, /topics 应为数组/],
    ['items.ranked', { items: {} }, /items 应为数组/],
    ['memory.selected', { decisions: null }, /decisions 应为数组/],
    ['memory.selected', { retrieval_ms: 1.5 }, /retrieval_ms 应为整数/],
    ['retrieval.skipped', { reason: '' }, /reason 应为非空字符串/],
    ['response.delta', { text: '' }, /text 应为非空字符串/],
    ['response.completed', { segments: [] }, /segments 应为非空数组/],
    ['response.completed', { done_reason: '' }, /done_reason 应为非空字符串/],
    ['response.completed', { generation_ms: 'fast' }, /generation_ms 应为整数/],
    ['response.completed', { removed_turns: 1.5 }, /removed_turns 应为整数/],
    ['request.completed', { log_saved: 'true' }, /log_saved 应为布尔值/],
    ['request.error', { retryable: 0 }, /retryable 应为布尔值/],
    ['request.error', { message: '' }, /message 应为非空字符串/],
  ];
  for (const [event, patch, expected] of cases) {
    assert.throws(() => assertPayload(event, withField(event, patch)), expected, event + ' ' + JSON.stringify(patch));
  }
});

test('缺失必需字段同样报错', () => {
  const missingModel = { ...VALID['request.started'] };
  delete missingModel.model;
  assert.throws(() => assertPayload('request.started', missingModel), /model 应为字符串/);
  const missingText = { ...VALID['response.completed'] };
  delete missingText.text;
  assert.throws(() => assertPayload('response.completed', missingText), /text 应为字符串/);
});

test('request.error 的 total_ms 可选但必须是整数', () => {
  const base = VALID['request.error'];
  assert.doesNotThrow(() => assertPayload('request.error', base));
  assert.doesNotThrow(() => assertPayload('request.error', { ...base, total_ms: 0 }));
  assert.throws(() => assertPayload('request.error', { ...base, total_ms: 1.5 }), /total_ms 应为整数/);
  assert.throws(() => assertPayload('request.error', { ...base, total_ms: '12' }), /total_ms 应为整数/);
  assert.doesNotThrow(() => assertPayload('request.error', { ...base, total_ms: 1234 }));
});

test('未知事件与 payload 非对象都拒绝', () => {
  assert.throws(() => assertPayload('nope', {}), /未知 SSE 事件/);
  assert.throws(() => assertPayload('request.started', null), /payload 不是对象/);
  assert.throws(() => assertPayload('request.started', []), /payload 不是对象/);
});

test('错误类型是 ProtocolError，页面可映射成 PROTOCOL_ERROR', () => {
  try {
    assertPayload('response.delta', { text: 5 });
  } catch (error) {
    assert.ok(error instanceof ProtocolError);
    return;
  }
  assert.fail('应当抛出');
});
