(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.Protocol = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  // SSE 帧解析的唯一实现：feed 喂原始字节、finish 收尾；任何协议偏差都抛 ProtocolError。
  // 与页面解耦（不碰 DOM），页面的 createSseParser 只是它的薄封装。
  class ProtocolError extends Error {}

  function createParser(requestId, onRecord) {
    let buffer = '';
    let lastSeq = 0;
    let pending = {};
    const decoder = new TextDecoder('utf-8', { fatal: true });

    function handleLine(line) {
      if (line === '') { dispatch(); return; }
      if (line.startsWith(':')) return;
      const colon = line.indexOf(':');
      if (colon < 0) return;
      const field = line.slice(0, colon);
      let value = line.slice(colon + 1);
      if (value.startsWith(' ')) value = value.slice(1);
      if (field === 'data') {
        pending.data = pending.data === undefined ? value : pending.data + '\n' + value;
      } else if (field === 'event') {
        pending.event = value;
      } else if (field === 'id') {
        pending.id = value;
      }
    }

    function dispatch() {
      if (!pending.event && pending.data === undefined) { pending = {}; return; }
      if (!pending.event || pending.data === undefined) {
        pending = {};
        throw new ProtocolError('SSE 事件缺少 event 或 data');
      }
      const eventName = pending.event;
      let record;
      try {
        record = JSON.parse(pending.data);
      } catch (_) {
        pending = {};
        throw new ProtocolError('SSE data 不是合法 JSON');
      }
      const frameId = pending.id;
      pending = {};
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new ProtocolError('SSE data 不是对象');
      }
      if (record.request_id !== requestId) return;
      if (!Number.isInteger(record.seq) || record.seq < 1) {
        throw new ProtocolError('SSE seq 非法');
      }
      if (frameId !== undefined && String(record.seq) !== String(frameId)) {
        throw new ProtocolError('SSE id 与 seq 不一致');
      }
      if (record.event !== eventName) {
        throw new ProtocolError('SSE event 字段与事件名不一致');
      }
      if (typeof record.elapsed_ms !== 'number') {
        throw new ProtocolError('SSE elapsed_ms 非法');
      }
      if (record.seq <= lastSeq) return;
      if (record.seq !== lastSeq + 1) {
        throw new ProtocolError('SSE seq 缺号：' + lastSeq + ' → ' + record.seq);
      }
      if (!record.payload || typeof record.payload !== 'object') {
        throw new ProtocolError('SSE payload 非法');
      }
      lastSeq = record.seq;
      onRecord(record);
    }

    function processLines(final) {
      for (;;) {
        const index = buffer.indexOf('\n');
        if (index < 0) break;
        let line = buffer.slice(0, index);
        buffer = buffer.slice(index + 1);
        if (line.endsWith('\r')) line = line.slice(0, -1);
        handleLine(line);
      }
      if (final && buffer.length) {
        let line = buffer;
        buffer = '';
        if (line.endsWith('\r')) line = line.slice(0, -1);
        handleLine(line);
      }
      if (final && (pending.event || pending.data !== undefined)) {
        pending = {};
        throw new ProtocolError('SSE 事件没有以空行结束');
      }
    }

    return {
      feed(bytes) {
        buffer += decoder.decode(bytes, { stream: true });
        if (buffer.charCodeAt(0) === 0xFEFF) buffer = buffer.slice(1);
        processLines(false);
      },
      finish() {
        buffer += decoder.decode();
        if (buffer.charCodeAt(0) === 0xFEFF) buffer = buffer.slice(1);
        processLines(true);
      },
    };
  }

  // ---- 事件载荷契约（与服务端 app.py 的 emit 一一对应；只查必需字段，允许多余字段）----

  function fail(event, field, expected) {
    throw new ProtocolError(event + '.' + field + ' 应为' + expected);
  }

  function needString(event, payload, field, { nonEmpty = false, nullable = false } = {}) {
    const value = payload[field];
    if (nullable && (value === null || value === undefined)) return;
    if (typeof value !== 'string') fail(event, field, '字符串');
    if (nonEmpty && !value) fail(event, field, '非空字符串');
  }

  function needNumber(event, payload, field, { integer = false, nullable = false } = {}) {
    const value = payload[field];
    if (nullable && (value === null || value === undefined)) return;
    if (integer ? !Number.isInteger(value) : typeof value !== 'number' || !Number.isFinite(value)) {
      fail(event, field, integer ? '整数' : '数字');
    }
  }

  function needBoolean(event, payload, field) {
    if (typeof payload[field] !== 'boolean') fail(event, field, '布尔值');
  }

  function needArray(event, payload, field, { nonEmpty = false } = {}) {
    const value = payload[field];
    if (!Array.isArray(value)) fail(event, field, '数组');
    if (nonEmpty && value.length === 0) fail(event, field, '非空数组');
  }

  const PAYLOAD_RULES = {
    'request.started': p => {
      needString('request.started', p, 'model', { nonEmpty: true });
      needString('request.started', p, 'model_name', { nonEmpty: true });
      needString('request.started', p, 'model_digest', { nullable: true });
      needBoolean('request.started', p, 'rag_enabled');
      needString('request.started', p, 'index_version', { nullable: true });
    },
    'retrieval.started': p => needString('retrieval.started', p, 'query'),
    'topics.ranked': p => {
      needArray('topics.ranked', p, 'topics');
      needArray('topics.ranked', p, 'selected_topic_ids');
    },
    'items.ranked': p => {
      needArray('items.ranked', p, 'items');
      needArray('items.ranked', p, 'selected_topic_ids');
    },
    'memory.selected': p => {
      needArray('memory.selected', p, 'selected_ids');
      needArray('memory.selected', p, 'decisions');
      needString('memory.selected', p, 'context');
      needNumber('memory.selected', p, 'retrieval_ms', { integer: true, nullable: true });
    },
    'retrieval.skipped': p => needString('retrieval.skipped', p, 'reason', { nonEmpty: true }),
    'response.started': p => {
      needString('response.started', p, 'model_name', { nonEmpty: true });
      needString('response.started', p, 'model_digest', { nullable: true });
    },
    'response.delta': p => needString('response.delta', p, 'text', { nonEmpty: true }),
    'response.completed': p => {
      needString('response.completed', p, 'text', { nonEmpty: true });
      needArray('response.completed', p, 'segments', { nonEmpty: true });
      needString('response.completed', p, 'done_reason', { nonEmpty: true });
      needNumber('response.completed', p, 'generation_ms', { integer: true });
      if (p.removed_turns !== undefined) {
        needNumber('response.completed', p, 'removed_turns', { integer: true });
      }
    },
    'request.completed': p => {
      needNumber('request.completed', p, 'total_ms', { integer: true });
      needBoolean('request.completed', p, 'log_saved');
      needString('request.completed', p, 'log_error', { nullable: true });
    },
    'request.error': p => {
      needString('request.error', p, 'code', { nonEmpty: true });
      needString('request.error', p, 'stage', { nonEmpty: true });
      needString('request.error', p, 'message', { nonEmpty: true });
      needBoolean('request.error', p, 'retryable');
      // 可选：失败时的真实总耗时。
      if (p.total_ms !== undefined) {
        needNumber('request.error', p, 'total_ms', { integer: true });
      }
    },
  };

  function assertPayload(event, payload) {
    const rule = PAYLOAD_RULES[event];
    if (!rule) throw new ProtocolError('未知 SSE 事件：' + event);
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
      throw new ProtocolError(event + ' 的 payload 不是对象');
    }
    rule(payload);
  }

  function parseChunks(chunks, requestId, onRecord) {
    const parser = createParser(requestId, onRecord);
    chunks.forEach(chunk => parser.feed(chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk)));
    parser.finish();
  }

  return { ProtocolError, createParser, parseChunks, assertPayload };
});
