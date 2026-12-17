const UNTITLED_CONVERSATION = 'Untitled conversation';

/** A conversation's name as listed, with a placeholder for one without. */
export function conversationLabel(conversation: DatabaseConversation): string {
	return conversation.name || UNTITLED_CONVERSATION;
}

/**
 * The name search of a list of conversations, as the export picker and the import result both
 * show it: the query and the conversations whose name contains it.
 *
 * @param getConversations The list to search, read live.
 */
export function useConversationSearch(getConversations: () => DatabaseConversation[]) {
	let query = $state('');

	const filtered = $derived(
		getConversations().filter((conversation) =>
			conversationLabel(conversation).toLowerCase().includes(query.toLowerCase())
		)
	);

	return {
		get filtered() {
			return filtered;
		},
		get query() {
			return query;
		},
		set query(value: string) {
			query = value;
		}
	};
}
