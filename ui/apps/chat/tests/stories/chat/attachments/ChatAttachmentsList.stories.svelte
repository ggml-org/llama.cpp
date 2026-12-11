<script lang="ts" module>
	import {
		audioAttachment,
		gradientAttachment,
		imageAttachment,
		logoAttachment,
		mcpPromptAttachment,
		mcpResourceAttachment,
		notesAttachment,
		pdfAsImagesAttachment,
		pdfAttachment,
		textAttachment,
		uploadedArchive,
		uploadedAudio,
		uploadedGradient,
		uploadedImage,
		uploadedLogo,
		uploadedMcpPrompt,
		uploadedMcpPromptError,
		uploadedMcpPromptLoading,
		uploadedNotes,
		uploadedPdf,
		uploadedPdfPages,
		uploadedText,
		uploadedVideo,
		videoAttachment
	} from '../screen/fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ChatAttachmentsList from '#lib/components/app/chat/ChatAttachments/ChatAttachmentsList/ChatAttachmentsList.svelte';
	import ChatFormSystemMessageAttachment from '#lib/components/app/chat/ChatForm/ChatFormSystemMessageAttachment.svelte';
	import { CHAT_FORM_ATTACHMENT_IMAGE_HEIGHT_CLASS } from '#lib/constants/index.ts';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';
	import { expect } from 'storybook/test';

	const { Story } = defineMeta({
		component: ChatAttachmentsList,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/Chat/ChatAttachments/ChatAttachmentsList'
	});

	const onFileRemove = (id: string) => console.log('remove', id);
</script>

<!-- the MCP extension draws the MCP items -->
<Story
	asChild
	name="States"
	play={async ({ canvas }) => {
		// the stored MCP resource is MCP's own chip, not the default text chip
		await expect((await canvas.findAllByRole('button', { name: 'README.md' })).length).toBe(2);
		await expect(canvas.queryByRole('button', { name: 'Preview README.md' })).toBeNull();
	}}
>
	<StateGallery columns={1}>
		<StateGalleryItem label="Pending uploads" note="chat form, removable">
			<ChatAttachmentsList
				class="w-[40rem]"
				{onFileRemove}
				uploadedFiles={[uploadedImage, uploadedText, uploadedPdf]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Images only" note="readonly">
			<ChatAttachmentsList
				attachments={[imageAttachment, logoAttachment, gradientAttachment]}
				class="w-[40rem]"
				imageHeight="h-48"
				imageWidth="max-w-72"
				readonly
			/>
		</StateGalleryItem>

		<StateGalleryItem
			label="PDFs in the form"
			note="as text, then as pages: only the page one is previewed, and the tag is short"
		>
			<ChatAttachmentsList
				class="w-[40rem]"
				imageHeight={CHAT_FORM_ATTACHMENT_IMAGE_HEIGHT_CLASS}
				limitToSingleRow
				{onFileRemove}
				uploadedFiles={[uploadedPdf, uploadedPdfPages]}
			/>
		</StateGalleryItem>

		<StateGalleryItem
			label="Form row, with a system message"
			note="the row insets itself once, whatever leads it"
		>
			<ChatAttachmentsList
				class="w-[40rem]"
				imageHeight={CHAT_FORM_ATTACHMENT_IMAGE_HEIGHT_CLASS}
				leading={systemMessageLeading}
				limitToSingleRow
				{onFileRemove}
				uploadedFiles={[uploadedImage, uploadedPdfPages]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="PDF as pages, sent" note="a message has the room for the page count">
			<ChatAttachmentsList
				attachments={[pdfAsImagesAttachment]}
				class="w-[40rem]"
				imageHeight="h-24"
				readonly
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Files only">
			<ChatAttachmentsList
				class="w-[40rem]"
				{onFileRemove}
				uploadedFiles={[
					uploadedText,
					uploadedNotes,
					uploadedPdf,
					uploadedAudio,
					uploadedVideo,
					uploadedArchive
				]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Mixed, removable">
			<ChatAttachmentsList
				class="w-[40rem]"
				{onFileRemove}
				uploadedFiles={[uploadedImage, uploadedLogo, uploadedText, uploadedPdf, uploadedAudio]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Mixed, readonly" note="as shown in a sent message">
			<ChatAttachmentsList
				attachments={[
					imageAttachment,
					textAttachment,
					pdfAttachment,
					pdfAsImagesAttachment,
					audioAttachment,
					videoAttachment
				]}
				class="w-[40rem]"
				imageHeight="h-48"
				imageWidth="max-w-72"
				readonly
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Readonly text file">
			<ChatAttachmentsList attachments={[notesAttachment]} class="w-[40rem]" readonly />
		</StateGalleryItem>

		<StateGalleryItem label="MCP prompts" note="ready, loading, error">
			<ChatAttachmentsList
				class="w-[40rem]"
				{onFileRemove}
				uploadedFiles={[uploadedMcpPrompt, uploadedMcpPromptLoading, uploadedMcpPromptError]}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="MCP, readonly">
			<ChatAttachmentsList
				attachments={[mcpPromptAttachment, mcpResourceAttachment]}
				class="w-[40rem]"
				readonly
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Single row overflow">
			<ChatAttachmentsList
				class="w-[28rem]"
				limitToSingleRow
				{onFileRemove}
				uploadedFiles={[
					uploadedImage,
					uploadedLogo,
					uploadedGradient,
					uploadedText,
					uploadedNotes,
					uploadedPdf,
					uploadedAudio,
					uploadedVideo
				]}
			/>
		</StateGalleryItem>
	</StateGallery>
</Story>

{#snippet systemMessageLeading()}
	<ChatFormSystemMessageAttachment content="Answer as a senior reviewer." />
{/snippet}
