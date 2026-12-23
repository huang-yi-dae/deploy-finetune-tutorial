const test = require('node:test');
const assert = require('node:assert/strict');

const { visibleSegments, cleanHistoryText } = require('../web/segmentation.js');

test('普通文本与句末标点分段', () => {
  assert.deepEqual(visibleSegments('普通回复'), ['普通回复']);
  assert.deepEqual(visibleSegments('甲，乙。丙？丁…'), ['甲，乙。', '丙？', '丁…']);
  assert.deepEqual(visibleSegments('甲。\n乙'), ['甲。', '乙']);
});

test('首个完整标记出现前也缓存半个切分标记', () => {
  const marker = '<切分>';
  for (let length = 1; length < marker.length; length += 1) {
    assert.deepEqual(
      visibleSegments('甲' + marker.slice(0, length)),
      ['甲'],
      `partial marker length ${length}`
    );
  }
});

test('完整切分标记正常分段', () => {
  assert.deepEqual(visibleSegments('甲<切分>乙'), ['甲', '乙']);
  assert.deepEqual(visibleSegments('甲<切分>乙<切分>丙'), ['甲', '乙', '丙']);
});

test('完整标记后的半个后缀继续缓存', () => {
  assert.deepEqual(visibleSegments('甲<切分>乙<切'), ['甲', '乙']);
});

test('旧闭合标记被剥离', () => {
  assert.deepEqual(visibleSegments('甲</切分>'), ['甲']);
});

test('最多保留三段，多余内容并回第三段', () => {
  assert.deepEqual(visibleSegments('甲。乙。丙。丁。'), ['甲。', '乙。', '丙。丁。']);
});

test('历史正文剥掉分段标记，避免污染下一轮上下文', () => {
  assert.equal(cleanHistoryText('甲<切分>乙'), '甲乙');
  assert.equal(cleanHistoryText('<切分>甲<切分>乙<切分>'), '甲乙');
  assert.equal(cleanHistoryText('甲</切分>乙'), '甲乙');
  assert.equal(cleanHistoryText('  普通正文。  '), '普通正文。');
  assert.equal(cleanHistoryText(''), '');
  assert.equal(cleanHistoryText(null), '');
});
