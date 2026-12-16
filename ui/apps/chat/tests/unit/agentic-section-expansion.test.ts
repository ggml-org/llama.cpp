// Truth table for the default expansion of agentic sections - what a tool call
// or a thought block does before the user touches it. One setting, Show work
// in progress, decides: the work a reply is doing right now expands with it,
// and the work it is done with stays folded.
//
// The interesting row is a call the agentic loop reports as running while its
// section is already TOOL_CALL: exec_shell_command persists an empty result
// before any output is read, so the section type alone cannot tell a live call
// from a finished one.

import { AgenticSectionType } from '#lib/enums/index.ts';
import type { AgenticSection } from '#lib/types/index.ts';
import { isSectionExpandedByDefault } from '#lib/utils/index.ts';
import { describe, expect, it } from 'vitest';

const CALL_ID = 'call-1';

function section(overrides: Partial<AgenticSection> = {}): AgenticSection {
	return { content: '', type: AgenticSectionType.TOOL_CALL, ...overrides };
}

function expanded(section: AgenticSection, flags: Record<string, unknown> = {}): boolean {
	return isSectionExpandedByDefault(section, {
		executingToolCallId: null,
		showWorkInProgress: false,
		...flags
	});
}

describe('isSectionExpandedByDefault', () => {
	it('expands a call whose arguments are streaming when the setting is on', () => {
		const streaming = section({
			toolCallId: CALL_ID,
			toolName: 'read_file',
			type: AgenticSectionType.TOOL_CALL_STREAMING
		});

		expect(expanded(streaming, { showWorkInProgress: true })).toBe(true);
		expect(expanded(streaming)).toBe(false);
	});

	it('expands a call waiting for its result when the setting is on', () => {
		const pending = section({ toolCallId: CALL_ID, type: AgenticSectionType.TOOL_CALL_PENDING });

		expect(expanded(pending, { showWorkInProgress: true })).toBe(true);
		expect(expanded(pending)).toBe(false);
	});

	it('collapses a finished call even with the setting on', () => {
		const finished = section({ toolCallId: CALL_ID, toolResult: 'output' });

		expect(expanded(finished, { showWorkInProgress: true })).toBe(false);
	});

	it('keeps the running call expanded even when its result is already persisted', () => {
		// exec_shell_command: empty result created, output still streaming
		const live = section({ toolCallId: CALL_ID, toolResult: '' });

		expect(expanded(live, { executingToolCallId: CALL_ID, showWorkInProgress: true })).toBe(true);
	});

	it('does not treat another call finishing as the running one', () => {
		const other = section({ toolCallId: 'call-2', toolResult: 'output' });

		expect(expanded(other, { executingToolCallId: CALL_ID, showWorkInProgress: true })).toBe(false);
	});

	it('still leaves the running call collapsed when the setting is off', () => {
		const live = section({ toolCallId: CALL_ID, toolResult: '' });

		expect(expanded(live, { executingToolCallId: CALL_ID })).toBe(false);
	});

	it('never reads a missing executing id as a running call', () => {
		expect(expanded(section({ toolCallId: CALL_ID }), { executingToolCallId: null })).toBe(false);
		expect(expanded(section({ type: AgenticSectionType.TEXT }), { executingToolCallId: '' })).toBe(
			false
		);
	});

	it('follows the setting for a thought in progress and never for a finished one', () => {
		expect(
			expanded(
				{ content: 'think', type: AgenticSectionType.REASONING_PENDING },
				{ showWorkInProgress: true }
			)
		).toBe(true);
		expect(expanded({ content: 'think', type: AgenticSectionType.REASONING_PENDING })).toBe(false);
		expect(
			expanded(
				{ content: 'think', type: AgenticSectionType.REASONING },
				{ showWorkInProgress: true }
			)
		).toBe(false);
	});

	it('never expands plain text', () => {
		expect(
			expanded(
				{ content: 'hello', type: AgenticSectionType.TEXT },
				{ executingToolCallId: CALL_ID, showWorkInProgress: true }
			)
		).toBe(false);
	});
});
