import { REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY } from '#lib/constants/index.ts';
import { ReasoningEffort, ServerRole } from '#lib/enums/index.ts';
import { ConversationPreferences } from '#lib/stores/conversations/preferences.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { ModelPropsManager } from '#lib/stores/models/props.svelte.ts';
import type { ApiLlamaCppServerProps } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

function createPreferences(): ConversationPreferences {
	return new ConversationPreferences({
		activeConversation: null,
		activeMessages: [],
		applyConversationUpdate: () => {},
		conversations: []
	});
}

function createPropsManager(): ModelPropsManager {
	return new ModelPropsManager({
		isModelLoaded: () => false,
		loadedModelIds: [],
		models: [],
		selectedModelName: null
	});
}

function makeProps(levels: string[]): ApiLlamaCppServerProps {
	return { chat_template_caps: { reasoning_effort_levels: levels } } as ApiLlamaCppServerProps;
}

describe('reasoning effort default', () => {
	let previous: string | null;

	beforeEach(() => {
		previous = localStorage.getItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY);
	});

	afterEach(() => {
		if (previous === null) localStorage.removeItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY);
		else localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, previous);
	});

	it('uses Medium when there is no saved choice', () => {
		localStorage.removeItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY);

		expect(createPreferences().pendingReasoningEffort).toBe(ReasoningEffort.MEDIUM);
	});

	it('keeps a saved choice', () => {
		localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, ReasoningEffort.HIGH);

		expect(createPreferences().pendingReasoningEffort).toBe(ReasoningEffort.HIGH);
	});
});

describe('reasoning effort levels', () => {
	let previousRole: typeof serverStore.role;
	let previousProps: typeof serverStore.props;

	beforeEach(() => {
		previousRole = serverStore.role;
		previousProps = serverStore.props;
		serverStore.role = ServerRole.MODEL;
	});

	afterEach(() => {
		serverStore.role = previousRole;
		serverStore.props = previousProps;
	});

	it('omits Default and resolves legacy default values to Medium', () => {
		serverStore.props = makeProps(['default', 'low', 'medium', 'high']);
		const manager = createPropsManager();

		expect(manager.getReasoningLevels('model').map((level) => level.value)).not.toContain(
			ReasoningEffort.DEFAULT
		);
		expect(manager.resolveReasoningEffort('model', ReasoningEffort.DEFAULT)).toBe(
			ReasoningEffort.MEDIUM
		);
	});

	it('uses the lowest available level when Medium is unavailable', () => {
		serverStore.props = makeProps(['low', 'high']);
		const manager = createPropsManager();

		expect(manager.resolveReasoningEffort('model', ReasoningEffort.DEFAULT)).toBe(
			ReasoningEffort.LOW
		);
	});
});
