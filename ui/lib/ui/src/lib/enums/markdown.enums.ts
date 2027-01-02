/** What the Markdown component asks the app to copy. */
export enum MarkdownCopyKind {
	CODE = 'code',
	DIAGRAM = 'diagram'
}

/** How the Markdown component draws a block that is still streaming. */
export enum MarkdownStreamingBlockKind {
	CODE = 'code',
	MERMAID = 'mermaid',
	SVG = 'svg'
}
