/** A call's arguments as an object: the model writes them as a JSON string, an empty one for none. */
export function parseToolArguments(args: string): Record<string, unknown> {
	const trimmed = args.trim();

	if (trimmed === '') return {};

	return JSON.parse(trimmed) as Record<string, unknown>;
}
