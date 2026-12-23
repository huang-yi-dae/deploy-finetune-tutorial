const test = require('node:test');
const assert = require('node:assert/strict');

const {
  ragState,
  sendBlockedReason,
  availableScreens,
  waitingDetail,
  warmReadyFromStatus,
} = require('../web/capabilities.js');

test('索引就绪且意图开启时勾选并生效', () => {
  assert.deepEqual(ragState({ locked: false, intent: true, indexReady: true }), {
    checked: true,
    disabled: false,
    active: true,
  });
});

test('索引失效但意图仍开：保持勾选、仍可点击、本轮不检索', () => {
  const state = ragState({ locked: false, intent: true, indexReady: false });
  assert.equal(state.checked, true);
  assert.equal(state.disabled, false, '必须能关掉，否则发送会被永久拦住');
  assert.equal(state.active, false);
});

test('索引失效且意图关闭：显示禁用，避免打开一个不可用的开关', () => {
  assert.deepEqual(ragState({ locked: false, intent: false, indexReady: false }), {
    checked: false,
    disabled: true,
    active: false,
  });
});

test('后端状态未知时禁用开关但保留勾选意图', () => {
  assert.deepEqual(ragState({ locked: false, intent: true, indexReady: false, statusReady: false }), {
    checked: true,
    disabled: true,
    active: false,
  });
  assert.equal(ragState({ intent: true, indexReady: true, statusReady: false }).disabled, true);
  // 不传 statusReady 时按就绪处理，保持旧调用语义
  assert.equal(ragState({ intent: true, indexReady: true }).disabled, false);
});

test('运行中锁定时不改变勾选状态', () => {
  const state = ragState({ locked: true, intent: true, indexReady: true });
  assert.equal(state.checked, true);
  assert.equal(state.disabled, true);
});

test('索引恢复后按用户意图自动生效', () => {
  assert.equal(ragState({ intent: true, indexReady: true }).active, true);
  assert.equal(ragState({ intent: false, indexReady: true }).active, false);
});

test('发送门控按锁定、模型、RAG、文本、长度的顺序给出原因', () => {
  const ok = { locked: false, modelOk: true, intent: true, indexReady: true, textOk: true, countOk: true };
  assert.equal(sendBlockedReason(ok), null);
  assert.equal(sendBlockedReason({ ...ok, locked: true }), 'locked');
  assert.equal(sendBlockedReason({ ...ok, modelOk: false }), 'model');
  assert.equal(sendBlockedReason({ ...ok, indexReady: false }), 'rag_unavailable');
  assert.equal(sendBlockedReason({ ...ok, textOk: false }), 'text');
  assert.equal(sendBlockedReason({ ...ok, countOk: false }), 'count');
});

test('出错后可回看的屏幕数按"回复优先"取', () => {
  assert.equal(availableScreens(), 0);
  assert.equal(availableScreens({}), 0);
  assert.equal(availableScreens({ hasItems: true }), 1);
  assert.equal(availableScreens({ hasResult: true }), 2);
  assert.equal(availableScreens({ hasItems: true, hasResult: true }), 2);
});

test('关掉 RAG 后索引失效不再拦发送', () => {
  const base = { locked: false, modelOk: true, intent: false, indexReady: false, textOk: true, countOk: true };
  assert.equal(sendBlockedReason(base), null);
});

test('后端预热中时说明真相，不假装已经在检索', () => {
  assert.equal(
    waitingDetail({ ragActive: true, warmReady: false }),
    '本地模型还在加载，第一条回复可能要等十几秒'
  );
});

test('预热完成后按 RAG 开关给出等待文案', () => {
  assert.equal(waitingDetail({ ragActive: true, warmReady: true }), '等待真实主题分数');
  assert.equal(waitingDetail({ ragActive: false, warmReady: true }), 'RAG 已关闭，等待模型输出');
});

test('后端没给 warmup 字段时按已就绪处理（兼容旧后端）', () => {
  assert.equal(waitingDetail({ ragActive: true, warmReady: null }), '等待真实主题分数');
  assert.equal(waitingDetail({ ragActive: false }), 'RAG 已关闭，等待模型输出');
});

test('预热状态只认 warmup.ready 的布尔值', () => {
  assert.equal(warmReadyFromStatus({ warmup: { ready: true } }), true);
  assert.equal(warmReadyFromStatus({ warmup: { ready: false } }), false);
});

test('没有 warmup 字段或没有状态时返回 null，不谎称在加载', () => {
  assert.equal(warmReadyFromStatus({}), null);
  assert.equal(warmReadyFromStatus({ warmup: {} }), null);
  assert.equal(warmReadyFromStatus({ warmup: { ready: 'false' } }), null);
  assert.equal(warmReadyFromStatus(null), null);
  assert.equal(warmReadyFromStatus(undefined), null);
});
