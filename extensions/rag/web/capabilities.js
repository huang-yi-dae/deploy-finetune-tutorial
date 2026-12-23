(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.Capabilities = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  // RAG 勾选框：checked 只表达用户意图，disabled 只在"不可用且意图本就关闭"时成立，
  // 否则用户在索引失效后既发不出消息、又关不掉 RAG。active 才是本轮是否真的检索。
  function ragState(options) {
    const source = options || {};
    const locked = !!source.locked;
    const intent = !!source.intent;
    const indexReady = !!source.indexReady;
    // 还没有 /api/status 时能力未知：控件一律禁用，但用户的勾选意图保留。
    const statusReady = source.statusReady === undefined ? true : !!source.statusReady;
    return {
      checked: intent,
      disabled: locked || !statusReady || (!indexReady && !intent),
      active: intent && indexReady,
    };
  }

  // 顺序与界面提示一致：先看锁定，再看模型，再看 RAG 意图与实际能力，最后看输入。
  function sendBlockedReason(options) {
    const source = options || {};
    if (source.locked) return 'locked';
    if (!source.modelOk) return 'model';
    if (source.intent && !source.indexReady) return 'rag_unavailable';
    if (!source.textOk) return 'text';
    if (!source.countOk) return 'count';
    return null;
  }

  // 出错后能回看几屏：只要有回复（哪怕只流了一部分）就能看结果屏，否则最多看到候选屏。
  // 主题屏不算独立可回看的产物——它总与候选一起出现，没有候选就没有可回看的主题。
  function availableScreens(options) {
    const source = options || {};
    if (source.hasResult) return 2;
    if (source.hasItems) return 1;
    return 0;
  }

  // 从 /api/status 的 warmup 字段读预热状态：null 表示后端没给这个字段（旧版本）。
  // 只有明确 false（正在加载）才该提示，避免把未知状态说成"在加载"。
  function warmReadyFromStatus(status) {
    const warmup = status && status.warmup;
    return warmup && typeof warmup.ready === 'boolean' ? warmup.ready : null;
  }

  // 后端还在预载本地模型时，第一条消息会等十几秒；这时说明真相，
  // 而不是假装已经在检索。warmReady 为 null 表示后端没给这个字段（旧版本）。
  function waitingDetail(source) {
    if (source && source.warmReady === false) {
      return '本地模型还在加载，第一条回复可能要等十几秒';
    }
    const ragActive = !!(source && source.ragActive);
    return ragActive ? '等待真实主题分数' : 'RAG 已关闭，等待模型输出';
  }

  return { ragState, sendBlockedReason, availableScreens, waitingDetail, warmReadyFromStatus };
});
