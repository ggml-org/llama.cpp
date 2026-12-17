<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import { SettingsSheet } from '#lib/components/app/settings/index.ts';
	import {
		SETTINGS_CHAT_SECTIONS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		SETTINGS_SECTION_TITLES,
		SETTINGS_SHEET_TEXT
	} from '#lib/constants/index.ts';
	import { screen } from 'storybook/test';

	// a phone's settings: a full-height sheet. Its first page has the search, the essentials and a
	// row for Advanced, whose page has a row per topic, the data's included; a row pushes its page,
	// and every change applies as it is made
	const { Story } = defineMeta({
		component: SettingsSheet,
		globals: { viewport: { isRotated: false, value: 'mobile2' } },
		parameters: {
			layout: 'fullscreen'
		},
		title: 'Llama Chat/Settings/SettingsSheet'
	});

	const titleOf = (slug: string) =>
		SETTINGS_CHAT_SECTIONS.find((section) => section.slug === slug)?.title ?? slug;

	type PlayContext = {
		userEvent: {
			click: (element: Element) => Promise<void>;
			type: (element: Element, text: string) => Promise<void>;
		};
	};

	/** Taps the rows named, one page after another, as a finger does. */
	function openPages(...rows: string[]) {
		return async ({ userEvent }: PlayContext) => {
			for (const name of rows) {
				await userEvent.click(await screen.findByRole('button', { name }));
			}

			await screen.findByRole('button', { name: 'Back' });
		};
	}
</script>

<Story args={{ open: true }} name="First page" />

<Story args={{ open: true }} name="Advanced" play={openPages(SETTINGS_SHEET_TEXT.ADVANCED)} />

<Story
	args={{ open: true }}
	name="Voice"
	play={openPages(SETTINGS_SHEET_TEXT.ADVANCED, titleOf(SETTINGS_SECTION_SLUGS.VOICE))}
/>

<Story
	args={{ open: true }}
	name="Import and export"
	play={openPages(SETTINGS_SHEET_TEXT.ADVANCED, SETTINGS_SECTION_TITLES.IMPORT_EXPORT)}
/>

<Story
	args={{ open: true }}
	name="Search"
	play={async ({ userEvent }) => {
		await userEvent.type(
			await screen.findByPlaceholderText(SETTINGS_SEARCH_TEXT.PLACEHOLDER),
			'model names'
		);
		await screen.findByText('Model names');
	}}
/>

<Story
	args={{ open: true }}
	name="Back to the first page"
	play={async (context) => {
		await openPages(SETTINGS_SHEET_TEXT.ADVANCED)(context);
		await context.userEvent.click(screen.getByRole('button', { name: 'Back' }));
		await screen.findByText(SETTINGS_SHEET_TEXT.APPEARANCE);
	}}
/>
