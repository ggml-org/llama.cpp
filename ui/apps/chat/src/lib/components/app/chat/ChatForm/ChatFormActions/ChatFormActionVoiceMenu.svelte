<!--
	The voice choices beside the chat form's microphone: which microphone records, the language
	it transcribes, and whether the voice always turns into text. The rest of the voice settings
	stay in Settings > Voice.
-->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import {
		listMicrophones,
		type Microphone,
		VOICE_MICROPHONE_AUTO,
		VOICE_MICROPHONE_DEFAULT
	} from '@ggml-org/llama-voice';
	import { Check, ChevronDown } from '@lucide/svelte';
	import {
		CHAT_FORM_PANEL_GAP_PX,
		ICON_CLASS_DEFAULT,
		SETTINGS_KEYS,
		VOICE_LANGUAGE_CODES,
		VOICE_MENU_TEXT,
		VOICE_SETTINGS_LABEL
	} from '#lib/constants/index.ts';
	import { VoiceInputMode } from '#lib/enums/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import { chatFormCardAnchor } from '#lib/utils/index.ts';

	interface Props {
		class?: string;
		disabled?: boolean;
	}

	let { class: className = '', disabled = false }: Props = $props();

	const MIC_KEY = SETTINGS_KEYS.VOICE_MICROPHONE;
	const LANGUAGE_KEY = SETTINGS_KEYS.VOICE_TRANSCRIPTION_LANGUAGE;
	const MODE_KEY = SETTINGS_KEYS.VOICE_INPUT_MODE;

	let microphones = $state<Microphone[]>([]);

	let open = $state(false);
	let triggerRef = $state<HTMLElement | null>(null);
	// clear of the chat form's card, as the model and context panels open
	const cardAnchor = $derived(open ? chatFormCardAnchor(triggerRef) : null);

	let config = $derived(settingsStore.config);
	let micCurrent = $derived(String(config[MIC_KEY] ?? VOICE_MICROPHONE_AUTO));
	let languageCurrent = $derived(String(config[LANGUAGE_KEY] ?? '').trim());
	let alwaysDictate = $derived(config[MODE_KEY] === VoiceInputMode.DICTATION);

	let micOptions = $derived.by(() => {
		const list = microphones
			.map((mic, index) => ({
				label: mic.label || VOICE_SETTINGS_LABEL.microphone(index + 1),
				value: mic.deviceId
			}))
			.filter((option) => option.value);
		const fixed = [VOICE_MICROPHONE_AUTO, VOICE_MICROPHONE_DEFAULT];

		// a microphone picked earlier that is not plugged in now stays visible as the choice
		if (!fixed.includes(micCurrent) && !list.some((option) => option.value === micCurrent)) {
			list.push({ label: VOICE_SETTINGS_LABEL.disconnectedMicrophone, value: micCurrent });
		}

		return [
			{ label: VOICE_SETTINGS_LABEL.automatic, value: VOICE_MICROPHONE_AUTO },
			{ label: VOICE_SETTINGS_LABEL.systemDefault, value: VOICE_MICROPHONE_DEFAULT },
			...list
		];
	});

	const languageNames = new Intl.DisplayNames(undefined, { type: 'language' });

	let languageOptions = $derived.by(() => {
		const codes: string[] = [...VOICE_LANGUAGE_CODES];

		// a language typed in earlier stays visible as the choice
		if (languageCurrent && !codes.includes(languageCurrent)) codes.push(languageCurrent);

		return codes
			.map((code) => ({ label: languageName(code), value: code }))
			.sort((a, b) => a.label.localeCompare(b.label));
	});

	let languageLabel = $derived(
		languageCurrent ? languageName(languageCurrent) : VOICE_MENU_TEXT.AUTO_LANGUAGE
	);

	function languageName(code: string): string {
		try {
			return languageNames.of(code) ?? code;
		} catch {
			return code;
		}
	}

	// the browser names its microphones only once the page may use one, so the list is read
	// again each time the menu opens
	function refreshMicrophones() {
		listMicrophones().then(
			(list) => (microphones = list),
			() => (microphones = [])
		);
	}

	function set(key: string, value: string) {
		settingsStore.updateConfig(key, value);
	}
</script>

{#snippet checkmark(selected: boolean)}
	{#if selected}
		<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-(--action-primary)" />
	{/if}
{/snippet}

<DropdownMenu.Root bind:open onOpenChange={(isOpen) => isOpen && refreshMicrophones()}>
	<DropdownMenu.Trigger bind:ref={triggerRef} {disabled}>
		{#snippet child({ props })}
			<Button
				{...props}
				aria-label={VOICE_MENU_TEXT.TRIGGER}
				class="size-5 rounded-full p-0 has-[>svg]:px-0 text-muted-foreground hover:text-foreground data-[state=open]:text-foreground {className}"
				variant="ghost"
			>
				<ChevronDown class="size-3.5" />
			</Button>
		{/snippet}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content
		align="end"
		class="w-72"
		customAnchor={cardAnchor}
		sideOffset={CHAT_FORM_PANEL_GAP_PX}
	>
		<DropdownMenu.Group>
			<DropdownMenu.GroupHeading>{VOICE_MENU_TEXT.MICROPHONE}</DropdownMenu.GroupHeading>

			{#each micOptions as option (option.value)}
				<DropdownMenu.Item class="gap-3" onSelect={() => set(MIC_KEY, option.value)}>
					<span class="min-w-0 flex-1">{option.label}</span>

					{@render checkmark(option.value === micCurrent)}
				</DropdownMenu.Item>
			{/each}
		</DropdownMenu.Group>

		<DropdownMenu.Separator />

		<DropdownMenu.Sub>
			<DropdownMenu.SubTrigger class="gap-3">
				<span class="flex-1">{VOICE_MENU_TEXT.LANGUAGE}</span>

				<span class="truncate text-muted-foreground">{languageLabel}</span>
			</DropdownMenu.SubTrigger>

			<DropdownMenu.SubContent class="max-h-80 w-56 overflow-y-auto">
				<DropdownMenu.Item class="gap-3" onSelect={() => set(LANGUAGE_KEY, '')}>
					<span class="flex-1">{VOICE_MENU_TEXT.AUTO_LANGUAGE}</span>

					{@render checkmark(!languageCurrent)}
				</DropdownMenu.Item>

				<DropdownMenu.Separator />

				{#each languageOptions as option (option.value)}
					<DropdownMenu.Item class="gap-3" onSelect={() => set(LANGUAGE_KEY, option.value)}>
						<span class="flex-1">{option.label}</span>

						{@render checkmark(option.value === languageCurrent)}
					</DropdownMenu.Item>
				{/each}
			</DropdownMenu.SubContent>
		</DropdownMenu.Sub>

		<DropdownMenu.Item
			class="gap-3"
			closeOnSelect={false}
			onSelect={() => set(MODE_KEY, alwaysDictate ? VoiceInputMode.AUTO : VoiceInputMode.DICTATION)}
		>
			<span class="flex-1">{VOICE_MENU_TEXT.ALWAYS_DICTATE}</span>

			<Switch
				aria-hidden="true"
				checked={alwaysDictate}
				class="pointer-events-none"
				size="md"
				tabindex={-1}
			/>
		</DropdownMenu.Item>
	</DropdownMenu.Content>
</DropdownMenu.Root>
