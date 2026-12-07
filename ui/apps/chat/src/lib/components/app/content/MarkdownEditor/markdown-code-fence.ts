// Opening a code block as it is typed: the last backticks of an opening fence write the
// closing fence too and put the cursor between them, so what comes next is code.

import { CODE_BLOCK_NAMES } from './markdown-blocks';
import { syntaxTree } from '@codemirror/language';
import { type EditorState, type Extension } from '@codemirror/state';
import { EditorView } from '@codemirror/view';

/** The fence that opens and closes a fenced code block. */
const CODE_FENCE = '```';
/** What a single input can add to a line to complete that fence, from a key or a gesture. */
const FENCE_COMPLETIONS = ['`', '``', '```'];
/** Markdown lets a fence be indented by up to three spaces. */
const MAX_FENCE_INDENT = 3;

/**
 * Whether the cursor sits after a line that `typed` makes an opening fence all by itself:
 * the fence's backticks, indented as markdown allows, with nothing else on the line.
 */
function opensFence(state: EditorState, from: number, to: number, typed: string): boolean {
	const line = state.doc.lineAt(from);
	const fence = `${line.text.slice(0, from - line.from)}${typed}`;
	// What stands before the backticks, which is the line's indentation at most.
	const indent = fence.length - CODE_FENCE.length;

	return (
		to === from &&
		line.to === from &&
		indent >= 0 &&
		indent <= MAX_FENCE_INDENT &&
		fence.endsWith(CODE_FENCE) &&
		!fence.slice(0, indent).trim()
	);
}

/** Whether `pos` is below a code block that is still open, where a fence is only text. */
function inCodeBlock(state: EditorState, pos: number): boolean {
	const { from } = state.doc.lineAt(pos);

	// The start of a line falls between nodes, so ask what stands before it: a code block
	// that is still open reaches past the line, while a closed one stops before its newline.
	let node = syntaxTree(state).resolve(from, -1);

	// Up through the parents until the top node, which has none: that ends the walk.
	for (;;) {
		if (CODE_BLOCK_NAMES.has(node.name)) return node.from < from && node.to >= from;

		const parent = node.parent;

		if (!parent) break;

		node = parent;
	}

	return false;
}

/**
 * The last backticks of an opening fence close the code block they open right away: the
 * cursor moves to the next line, which already has the closing fence below it. A fence
 * inside a code block stays the text it is, and the block is one undo step.
 */
export function autoCloseCodeFence(): Extension {
	return EditorView.inputHandler.of((view, from, to, typed) => {
		if (
			// an input method may commit the backticks as part of a longer composition
			view.composing ||
			!FENCE_COMPLETIONS.includes(typed) ||
			!opensFence(view.state, from, to, typed) ||
			inCodeBlock(view.state, from)
		) {
			return false;
		}

		view.dispatch({
			// the fence, the line the cursor goes to, and the one that closes the block
			changes: { from, insert: `${typed}\n\n${CODE_FENCE}`, to },
			selection: { anchor: from + typed.length + 1 },
			userEvent: 'input.type'
		});

		return true;
	});
}
