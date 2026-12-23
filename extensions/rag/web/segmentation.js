(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.Segmentation = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const SPLIT_MARKER = '<切分>';
  const CLOSING_SPLIT_MARKER = '</切分>';
  const SENTENCE_SPLIT = /(?<=[。！？])|(?<=…)(?!…)|\n+/;

  function capSegments(segments) {
    if (segments.length <= 3) return segments;
    return segments.slice(0, 2).concat(segments.slice(2).join(''));
  }

  function trailingPartialMarkerLength(text) {
    const max = Math.min(SPLIT_MARKER.length - 1, text.length);
    for (let length = max; length >= 1; length -= 1) {
      if (SPLIT_MARKER.startsWith(text.slice(-length))) return length;
    }
    return 0;
  }

  function visibleSegments(text) {
    if (typeof text !== 'string' || !text) return [];
    text = text.split(CLOSING_SPLIT_MARKER).join('');
    const partial = trailingPartialMarkerLength(text);
    const streamingText = text.slice(0, text.length - partial);
    if (!text.includes(SPLIT_MARKER)) {
      return capSegments(streamingText.split(SENTENCE_SPLIT).map(part => part.trim()).filter(Boolean));
    }
    let rest = text;
    const parts = [];
    while (true) {
      const index = rest.indexOf(SPLIT_MARKER);
      if (index < 0) break;
      parts.push(rest.slice(0, index));
      rest = rest.slice(index + SPLIT_MARKER.length);
    }
    const restPartial = trailingPartialMarkerLength(rest);
    parts.push(rest.slice(0, rest.length - restPartial));
    return capSegments(parts.map(part => part.trim()).filter(Boolean));
  }

  // 历史里只放给用户看到的正文：旧模型的 <切分>/</切分> 是分段协议，不是回复内容，
  // 带进下一轮上下文会污染后续生成。
  function cleanHistoryText(text) {
    if (typeof text !== 'string' || !text) return '';
    return text.split(SPLIT_MARKER).join('').split(CLOSING_SPLIT_MARKER).join('').trim();
  }

  return { capSegments, visibleSegments, cleanHistoryText };
});
