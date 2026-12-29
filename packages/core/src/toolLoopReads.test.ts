// The calls of one answer that only read run at the same time, and a call that may change something waits for every
// call before it (toolLoop.ts). The tools here wait on gates the test opens, so no test depends on a clock.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { ConversationApproval } from './approval/approvalGate.ts';
import { CHANGES_DATA_ARGUMENT } from './approval/readOnlyClaim.ts';
import { runConversation } from './toolLoop.ts';
import type { ChatMessage, ProviderSession, ToolCall, ToolSource } from './types.ts';

const QUESTION: ChatMessage[] = [{ role: 'user', content: 'Compare these books' }];
const read = (id: string): ToolCall => ({ id, name: 'get_book', arguments: { id } });
const order = (id: string): ToolCall => ({ id, name: 'place_order', arguments: { id } });

// A model that asks for `calls` in one answer, then writes its answer.
function modelAsking(...calls: ToolCall[]): ProviderSession {
  let asked = false;
  return {
    providerId: 'test',
    model: 'test',
    chat: async () => {
      const message = asked
        ? { role: 'assistant' as const, content: 'Done.' }
        : { role: 'assistant' as const, content: '', toolCalls: calls };
      asked = true;
      return { message, finishReason: message.toolCalls ? 'toolCalls' : 'stop', model: 'm' };
    },
  };
}

// A shop whose tools answer once the test calls `finish` with the id of the call. `log` holds what started and ended.
function heldShop() {
  const log: string[] = [];
  const gates = new Map<string, () => void>();
  const tools: ToolSource = {
    listTools: async () => [
      { name: 'get_book', description: 'Read a book', inputSchema: {}, annotations: { readOnlyHint: true } },
      { name: 'place_order', description: 'Order a book', inputSchema: {} },
    ],
    callTool: async (_name, _args, options) => {
      const id = options!.callId!;
      log.push(`start ${id}`);
      await new Promise<void>((resolve) => gates.set(id, resolve));
      log.push(`end ${id}`);
      return `result ${id}`;
    },
  };
  const finish = async (id: string) => {
    gates.get(id)!();
    await settled();
  };
  return { tools, log, finish };
}

// Lets every promise that can settle now settle.
const settled = () => new Promise((resolve) => setImmediate(resolve));

const resultsOf = (added: ChatMessage[]) => added.flatMap((message) => (
  message.role === 'tool' ? [`${message.toolCallId}: ${String(message.content)}`] : []));

test('the calls of one answer that only read start together, and their results keep the order of the calls',
  async () => {
    const { tools, log, finish } = heldShop();
    const running = runConversation({
      session: modelAsking(read('a'), read('b'), read('c')), messages: QUESTION, tools,
    });
    await settled();
    assert.deepEqual(log, ['start a', 'start b', 'start c']);
    await finish('c');
    await finish('a');
    await finish('b');
    assert.deepEqual(resultsOf(await running), ['a: result a', 'b: result b', 'c: result c']);
  });

test('a call that may change something waits for the reads before it, and the reads after it wait for it', async () => {
  const { tools, log, finish } = heldShop();
  const running = runConversation({
    session: modelAsking(read('a'), read('b'), order('o'), read('c')), messages: QUESTION, tools,
  });
  await settled();
  await finish('b');
  assert.deepEqual(log, ['start a', 'start b', 'end b']);
  await finish('a');
  assert.deepEqual(log.slice(3), ['end a', 'start o']);
  await finish('o');
  assert.deepEqual(log.slice(5), ['end o', 'start c']);
  await finish('c');
  assert.deepEqual(resultsOf(await running), ['a: result a', 'b: result b', 'o: result o', 'c: result c']);
});

test('two calls to a tool with no read only label still run one after the other', async () => {
  const { tools, log, finish } = heldShop();
  const running = runConversation({ session: modelAsking(order('o1'), order('o2')), messages: QUESTION, tools });
  await settled();
  assert.deepEqual(log, ['start o1']);
  await finish('o1');
  await finish('o2');
  await running;
  assert.deepEqual(log, ['start o1', 'end o1', 'start o2', 'end o2']);
});

test('a read the model says changes data waits for the calls before it, then for its card', async () => {
  const { tools, log, finish } = heldShop();
  const cards: string[] = [];
  const approval: ConversationApproval = {
    policy: { mode: 'trust' },
    ask: async ({ call }) => {
      cards.push(call.id);
      return 'approve';
    },
  };
  const claimed = { ...read('b'), arguments: { id: 'b', [CHANGES_DATA_ARGUMENT]: true } };
  const running = runConversation({ session: modelAsking(read('a'), claimed), messages: QUESTION, tools, approval });
  await settled();
  assert.deepEqual([log, cards], [['start a'], []]);
  await finish('a');
  assert.deepEqual([log, cards], [['start a', 'end a', 'start b'], ['b']]);
  await finish('b');
  await running;
});

test('a Stop while several reads run ends the conversation once, and no hook hears a late result', async () => {
  const { tools, log, finish } = heldShop();
  const stop = new AbortController();
  const heard: string[] = [];
  const running = runConversation({
    session: modelAsking(read('a'), read('b')), messages: QUESTION, tools, signal: stop.signal,
    onToolResult: (call) => heard.push(call.id),
  });
  await settled();
  await finish('a');
  stop.abort();
  await assert.rejects(running, { name: 'AbortError' });
  await finish('b');
  assert.deepEqual([log.length, heard], [4, ['a']]);
});

test('a hook that throws on one read stops the reads beside it, and ends the conversation at once', async () => {
  const { tools, log, finish } = heldShop();
  const heard: string[] = [];
  const running = runConversation({
    session: modelAsking(read('a'), read('b')), messages: QUESTION, tools,
    onToolResult: (call) => {
      heard.push(call.id);
      throw new Error('the page failed');
    },
  });
  await settled();
  const ended = assert.rejects(running, { message: 'the page failed' });
  await finish('a');
  // Nobody finishes b, so a loop that waited for it would never end.
  await ended;
  await finish('b');
  assert.deepEqual([log.length, heard], [4, ['a']]);
});

test('a rule of the site that holds a tool back keeps its calls apart, whatever the label says', async () => {
  const { tools, log, finish } = heldShop();
  const approval: ConversationApproval = {
    policy: { mode: 'trust', rules: [{ tool: 'get_*', effect: 'ask' }] },
    ask: async () => 'approve',
  };
  const running = runConversation({ session: modelAsking(read('a'), read('b')), messages: QUESTION, tools, approval });
  await settled();
  assert.deepEqual(log, ['start a']);
  await finish('a');
  assert.deepEqual(log, ['start a', 'end a', 'start b']);
  await finish('b');
  await running;
});

test('a call that is refused between two reads holds neither back, and keeps its place in the results', async () => {
  const { tools, log, finish } = heldShop();
  const unknown: ToolCall = { id: 'u', name: 'not_offered', arguments: {} };
  const running = runConversation({ session: modelAsking(read('a'), unknown, read('b')), messages: QUESTION, tools });
  await settled();
  assert.deepEqual(log, ['start a', 'start b']);
  await finish('b');
  await finish('a');
  const ids = (await running).flatMap((message) => (message.role === 'tool' ? [message.toolCallId] : []));
  assert.deepEqual(ids, ['a', 'u', 'b']);
});

test('a read whose tool owns the argument that contradicts its label runs alone', async () => {
  const { tools, log, finish } = heldShop();
  const owned: ToolSource = {
    ...tools,
    listTools: async () => [{
      name: 'get_book', description: 'Read a book', annotations: { readOnlyHint: true },
      inputSchema: { type: 'object', properties: { [CHANGES_DATA_ARGUMENT]: { type: 'boolean' } } },
    }],
  };
  const running = runConversation({ session: modelAsking(read('a'), read('b')), messages: QUESTION, tools: owned });
  await settled();
  assert.deepEqual(log, ['start a']);
  await finish('a');
  await finish('b');
  await running;
});
