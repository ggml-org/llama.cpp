<script lang="ts" module>
	import { activateBuiltInExtensions } from '../../helpers/extensions';
	import {
		cwdServerTools,
		fileAttachments,
		FORM_CLASS,
		globSearchResult,
		jpgAsset,
		loadingAttachment,
		mcpResources,
		mcpServers,
		mentionEntries,
		modelServerProps,
		ReasoningEffort,
		resetPointerEvents,
		routerModels,
		seedStores,
		SERVER_HOME,
		ServerRole,
		svgAsset,
		toGlobEntries
	} from './fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ChatScreenForm from '#lib/components/app/chat/ChatScreen/ChatScreenForm.svelte';
	import { attachmentTooltipText } from '#lib/constants/index.ts';
	import { expect, screen } from 'storybook/test';

	const { Story } = defineMeta({
		// the MCP stories show what the MCP extension adds to the form
		beforeEach: async () => {
			resetPointerEvents();
			await activateBuiltInExtensions();
		},
		component: ChatScreenForm,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/Chat/ChatForm/ChatScreenForm'
	});

	const modelServer = {
		serverProps: modelServerProps(),
		serverRole: ServerRole.MODEL
	};
</script>

<Story
	args={{ class: FORM_CLASS }}
	name="Default"
	play={async ({ canvas, userEvent }) => {
		const editor = await canvas.findByRole('textbox');
		const submitButton = await canvas.findByRole('button', { name: 'Send' });

		// Expect the input to be focused after the component is mounted
		await expect(editor).toHaveFocus();

		// Expect the submit button to be disabled
		await expect(submitButton).toBeDisabled();

		const text = 'What is the meaning of life?';

		await userEvent.clear(editor);
		await userEvent.type(editor, text);

		await expect(editor).toHaveTextContent(text);

		const fileInput = document.querySelector('input[type="file"]');

		await expect(fileInput).not.toHaveAttribute('accept');
	}}
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() => seedStores(modelServer)}
	name="WithText"
	play={async ({ canvas, userEvent }) => {
		const editor = await canvas.findByRole('textbox');

		await userEvent.type(editor, 'Explain how the KV cache works in llama.cpp');
	}}
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() => seedStores(modelServer)}
	name="WithCodeSpan"
	play={async ({ canvas, userEvent }) => {
		const editor = await canvas.findByRole('textbox');

		// the live-preview editor renders a complete code span as it is typed
		await userEvent.type(editor, 'Why does `npm run check` fail after `npm install`?');
	}}
/>

<Story args={{ class: FORM_CLASS, isLoading: true }} name="Loading" />

<Story args={{ class: FORM_CLASS, disabled: true }} name="Disabled" />

<Story
	args={{
		class: FORM_CLASS,
		uploadedFiles: fileAttachments
	}}
	name="WithFileAttachments"
	play={async ({ canvas }) => {
		const jpgAttachment = canvas.getByAltText('1.jpg');
		const svgAttachment = canvas.getByAltText('hf-logo.svg');

		await expect(jpgAttachment).toHaveAttribute('src', jpgAsset);
		await expect(svgAttachment).toHaveAttribute('src', svgAsset);
		await expect(canvas.getByText('example.pdf')).toBeInTheDocument();
		await expect(canvas.getByText('342.82 KB')).toBeInTheDocument();
	}}
/>

<!-- the loading attachment is an MCP prompt, which the MCP extension draws -->
<Story
	args={{ class: FORM_CLASS, uploadedFiles: [fileAttachments[0], loadingAttachment] }}
	beforeEach={activateBuiltInExtensions}
	name="WithLoadingAttachment"
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() =>
		seedStores({
			serverProps: modelServerProps({ modalities: { audio: true, video: false, vision: true } }),
			serverRole: ServerRole.MODEL
		})}
	name="WithRecordButton"
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() => seedStores({ ...modelServer, reasoningEffort: ReasoningEffort.HIGH })}
	name="WithReasoningEffort"
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() =>
		seedStores({
			models: routerModels,
			selectedModelId: 'removed-model',
			serverProps: modelServerProps({ role: ServerRole.ROUTER }),
			serverRole: ServerRole.ROUTER
		})}
	name="ModelNotAvailable"
	play={async ({ canvas, userEvent }) => {
		const editor = await canvas.findByRole('textbox');

		await userEvent.type(editor, 'Hello');
	}}
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() => seedStores({ mcpResources, mcpServers })}
	name="WithMcpResources"
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() =>
		seedStores({
			...modelServer,
			pendingCwd: `${SERVER_HOME}/llama.cpp/ui/apps/chat`,
			serverHome: SERVER_HOME,
			serverTools: cwdServerTools
		})}
	name="WithWorkingDirectory"
/>

<Story
	args={{ class: FORM_CLASS }}
	name="AddMenuOpen"
	play={async ({ canvas, userEvent }) => {
		await userEvent.click(await canvas.findByRole('button', { name: attachmentTooltipText(true) }));
		await screen.findByRole('menu');
	}}
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() =>
		seedStores({
			...modelServer,
			mcpServers,
			serverHome: SERVER_HOME,
			serverTools: cwdServerTools
		})}
	name="CommandPickerOpen"
	play={async ({ canvas, userEvent }) => {
		await userEvent.type(await canvas.findByRole('textbox'), '/');
		await screen.findByText('/prompt');
	}}
/>

<Story
	args={{ class: FORM_CLASS }}
	beforeEach={() =>
		seedStores({
			...modelServer,
			globSearch: globSearchResult(toGlobEntries(mentionEntries)),
			serverHome: SERVER_HOME,
			serverTools: cwdServerTools
		})}
	name="MentionPickerOpen"
	play={async ({ canvas, userEvent }) => {
		await userEvent.type(await canvas.findByRole('textbox'), 'Look at @chat');
		await screen.findByText('ChatForm.svelte');
	}}
/>
