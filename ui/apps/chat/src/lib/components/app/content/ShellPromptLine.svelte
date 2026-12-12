<script lang="ts">
	// The prompt line of a shell command, as a terminal shows it: the working directory with the
	// home folder abbreviated, a dim `$`, then the command, highlighted when given its HTML.
	import { toolsStore } from '#lib/stores/index.ts';
	import { abbreviateHome } from '#lib/utils/index.ts';

	interface Props {
		command: string;
		cwd?: string;
		/** The command highlighted as bash, rendered instead of the plain text */
		highlightedHtml?: string;
		/** A blinking block after the command, while it is still being written */
		cursor?: boolean;
		/** Keep it on one line, cutting the command short, instead of wrapping it */
		singleLine?: boolean;
	}

	let { command, cursor = false, cwd, highlightedHtml, singleLine = false }: Props = $props();

	const cwdLabel = $derived(cwd ? abbreviateHome(cwd, toolsStore.serverHome) : '');
</script>

<span class={['shell-prompt-line font-mono', singleLine && 'flex min-w-0 items-baseline']}>
	{#if cwd}
		<span class="shell-cwd shrink-0" title={cwd}>{cwdLabel}</span>
	{/if}

	<span class="shell-dollar shrink-0">$</span>

	<span class={['shell-command', singleLine ? 'min-w-0 truncate' : 'wrap']} title={command}>
		{#if highlightedHtml}
			{@html highlightedHtml}
		{:else}
			{command}
		{/if}
	</span>

	{#if cursor}
		<span class="shell-cursor"></span>
	{/if}
</span>

<style>
	.shell-prompt-line {
		--shell-prompt-gap: 0.4rem;
		--shell-dollar-opacity: 0.55;
	}

	.shell-cwd,
	.shell-dollar {
		color: var(--fg-muted);
		margin-right: var(--shell-prompt-gap);
	}

	.shell-dollar {
		opacity: var(--shell-dollar-opacity);
	}

	.shell-command.wrap {
		white-space: pre-wrap;
		word-break: break-word;
	}

	.shell-cursor {
		display: inline-block;
		width: 0.5em;
		height: 1.05em;
		margin-left: 0.15rem;
		vertical-align: text-bottom;
		background: var(--fg-default);
		animation: shell-cursor-blink 1.1s steps(1) infinite;
	}

	@keyframes shell-cursor-blink {
		50% {
			opacity: 0;
		}
	}
</style>
