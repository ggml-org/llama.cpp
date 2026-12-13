<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ChatFormBackgroundTaskRow from '#lib/components/app/chat/ChatForm/ChatFormBackgroundTasks/ChatFormBackgroundTaskRow.svelte';
	import { MS_PER_SECOND } from '#lib/constants/index.ts';
	import { BackgroundTaskStatus } from '#lib/enums/index.ts';
	import type { BackgroundTask } from '#lib/types/index.ts';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';

	// one task of the background tasks dialog: its description, Stop, and its shell
	// command over the output it printed
	const { Story } = defineMeta({
		component: ChatFormBackgroundTaskRow,
		parameters: {
			layout: 'padded'
		},
		title: 'Llama Chat/Chat/ChatForm/ChatFormBackgroundTaskRow'
	});

	const STARTED_AT = Math.floor(Date.now() / MS_PER_SECOND);

	const task = (overrides: Partial<BackgroundTask>): BackgroundTask => ({
		command: 'npx -y http-server /tmp/hello-world -p 8780',
		cwd: '/tmp',
		description: 'Serve the hello world page',
		id: 1,
		started_at: STARTED_AT,
		status: BackgroundTaskStatus.RUNNING,
		...overrides
	});
</script>

<Story asChild name="States">
	<StateGallery columns={1}>
		<StateGalleryItem label="With a description">
			<ChatFormBackgroundTaskRow task={task({ id: 1 })} />
		</StateGalleryItem>

		<StateGalleryItem label="Command only">
			<ChatFormBackgroundTaskRow
				task={task({
					command: 'npm run build -- --watch',
					description: '',
					id: 2
				})}
			/>
		</StateGalleryItem>
	</StateGallery>
</Story>
