<script lang="ts" module>
	import { seedServerHealth, seedSignInStates, servers, signInServers } from './fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import McpServerCard from '#lib/extensions/mcp/components/McpServerCard/McpServerCard.svelte';
	import McpServerDetails from '#lib/extensions/mcp/components/McpServerCard/McpServerDetails.svelte';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';
	import { expect, within } from 'storybook/test';

	const { Story } = defineMeta({
		component: McpServerCard,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/MCP/McpServerCard'
	});

	const handlers = {
		onDelete: () => console.log('delete'),
		onDetails: () => console.log('details'),
		onEdit: () => console.log('edit'),
		onUpdate: (updates: object) => console.log('update', updates)
	};
</script>

<Story asChild beforeEach={seedServerHealth} name="Default">
	<StateGallery columns={2} minItemWidth="24rem">
		<StateGalleryItem label="Connected">
			<McpServerCard {...handlers} server={servers.connected} />
		</StateGalleryItem>

		<StateGalleryItem label="Connecting">
			<McpServerCard {...handlers} server={servers.connecting} />
		</StateGalleryItem>

		<StateGalleryItem label="Error">
			<McpServerCard {...handlers} server={servers.error} />
		</StateGalleryItem>
	</StateGallery>
</Story>

<Story
	asChild
	beforeEach={seedSignInStates}
	name="Sign-in"
	play={async ({ canvas }) => {
		await expect(await canvas.findByText('Sign in required')).toBeInTheDocument();
		await expect(canvas.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
		await expect(canvas.getByText('Finish signing in')).toBeInTheDocument();
		await expect(canvas.getByLabelText('Client ID')).toBeInTheDocument();
		// The gallery labels its item with the same words as the card's status
		await expect(canvas.getAllByText('Signed in').length).toBeGreaterThan(1);
		await expect(canvas.getAllByText('With auth.example.com.')).toHaveLength(2);
		await expect(canvas.getByRole('button', { name: 'Sign out' })).toBeInTheDocument();
	}}
>
	<StateGallery columns={2} minItemWidth="24rem">
		<StateGalleryItem label="Needs a sign-in">
			<McpServerCard {...handlers} server={signInServers.needsSignIn} />
		</StateGalleryItem>

		<StateGalleryItem label="Signing in">
			<McpServerCard {...handlers} server={signInServers.signingIn} />
		</StateGalleryItem>

		<StateGalleryItem label="Needs a client ID">
			<McpServerCard {...handlers} server={signInServers.needsClientId} />
		</StateGalleryItem>

		<StateGalleryItem label="Signed in">
			<McpServerCard {...handlers} server={signInServers.signedIn} />
		</StateGalleryItem>
	</StateGallery>
</Story>

<!-- a server that works without signing in offers its sign-in in the details, not in the list -->
<Story
	asChild
	beforeEach={seedSignInStates}
	name="Optional sign-in"
	play={async ({ canvas }) => {
		const card = within(await canvas.findByTestId('card'));
		const details = within(canvas.getByTestId('details'));

		await expect(card.queryByRole('button', { name: 'Sign in' })).toBeNull();
		await expect(details.getByText('Works without signing in')).toBeInTheDocument();
		await expect(details.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
	}}
>
	<StateGallery columns={2} minItemWidth="24rem">
		<StateGalleryItem label="In the list">
			<div data-testid="card">
				<McpServerCard {...handlers} server={signInServers.optional} />
			</div>
		</StateGalleryItem>

		<StateGalleryItem label="In the details">
			<div data-testid="details">
				<McpServerDetails {...handlers} onBack={() => {}} server={signInServers.optional} />
			</div>
		</StateGalleryItem>
	</StateGallery>
</Story>
