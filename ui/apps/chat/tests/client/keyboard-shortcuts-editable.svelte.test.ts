import { EditorView, placeholder } from '@codemirror/view';
import { KeyboardKey } from '#lib/enums/index.ts';
import { useKeyboardShortcuts } from '#lib/hooks/use-keyboard-shortcuts.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const MODIFIERS = [{ metaKey: true }, { ctrlKey: true }];
const KEYS = [KeyboardKey.ARROW_UP, KeyboardKey.ARROW_DOWN];

describe.each(MODIFIERS)('conversation navigation shortcuts with %o', (modifier) => {
	const callbacks = {
		navigateToNextConversation: vi.fn(),
		navigateToPrevConversation: vi.fn()
	};
	const views: EditorView[] = [];

	function press(target: EventTarget, key: string, init: KeyboardEventInit = {}) {
		const event = new KeyboardEvent('keydown', {
			bubbles: true,
			cancelable: true,
			key,
			shiftKey: true,
			...modifier,
			...init
		});

		target.dispatchEvent(event);

		return event;
	}

	function mountEditor(doc: string) {
		const view = new EditorView({
			doc,
			extensions: [placeholder('Type a message...')],
			parent: document.body
		});

		views.push(view);

		return view.contentDOM;
	}

	function mount(html: string) {
		document.body.insertAdjacentHTML('beforeend', html);

		return document.body.lastElementChild!;
	}

	function navigations() {
		return (
			callbacks.navigateToPrevConversation.mock.calls.length +
			callbacks.navigateToNextConversation.mock.calls.length
		);
	}

	// a fresh hook per test, as a run of switches carries over from one key press to the next
	let handleKeydown: (event: KeyboardEvent) => void;

	beforeEach(() => {
		({ handleKeydown } = useKeyboardShortcuts(callbacks));
		window.addEventListener('keydown', handleKeydown);
	});

	afterEach(() => {
		window.removeEventListener('keydown', handleKeydown);
		views.splice(0).forEach((view) => view.destroy());
		vi.clearAllMocks();

		document.body.innerHTML = '';
	});

	it('switch conversation outside a field, in an empty field and on a non-text control', () => {
		const targets = [
			document.body,
			mount('<input />'),
			mount('<textarea></textarea>'),
			mount('<div contenteditable="true"></div>'),
			mountEditor(''),
			mount('<input type="checkbox" />'),
			mount('<select><option>Model</option></select>'),
			// a focused preview link inside an editor with a draft
			mount(
				'<div contenteditable="true">draft <a href="#" contenteditable="false">link</a></div>'
			).querySelector('a')!
		];

		for (const target of targets) {
			for (const key of KEYS) {
				expect(press(target, key).defaultPrevented).toBe(true);
			}
		}

		expect(callbacks.navigateToPrevConversation).toHaveBeenCalledTimes(targets.length);
		expect(callbacks.navigateToNextConversation).toHaveBeenCalledTimes(targets.length);
	});

	it('leave the keys to text selection in a field with text', () => {
		const targets = [
			mount('<input value="draft" />'),
			mount('<textarea>draft</textarea>'),
			// an empty line of an editor whose text is on another line
			mount('<div contenteditable="true"><p>draft</p><p></p></div>').querySelector('p:empty')!,
			mountEditor('line one\nline two')
		];

		for (const target of targets) {
			for (const key of KEYS) {
				expect(press(target, key).defaultPrevented).toBe(false);
			}
		}

		expect(navigations()).toBe(0);
	});

	it('leave the keys to the IME while it composes', () => {
		const editor = mountEditor('');

		for (const key of KEYS) {
			expect(press(editor, key, { isComposing: true }).defaultPrevented).toBe(false);
		}

		expect(navigations()).toBe(0);
	});

	it('keep switching past a draft the last switch restored, until another key is pressed', () => {
		expect(press(mountEditor(''), KeyboardKey.ARROW_DOWN).defaultPrevented).toBe(true);

		// the next conversation restores its draft into the focused editor
		const draft = mountEditor('draft');

		expect(press(draft, KeyboardKey.ARROW_DOWN).defaultPrevented).toBe(true);
		press(draft, 'Shift');
		expect(press(draft, KeyboardKey.ARROW_UP).defaultPrevented).toBe(true);

		// typing hands the keys back to text selection
		press(draft, 'a', { ctrlKey: false, metaKey: false, shiftKey: false });

		expect(press(draft, KeyboardKey.ARROW_UP).defaultPrevented).toBe(false);
		expect(navigations()).toBe(3);
	});
});
