/** Pages of the phone's Add to chat sheet: its menu, the tool groups and one group's tools. */
export enum AddSheetPage {
	ROOT = 'root',
	TOOL_GROUP = 'tool-group',
	TOOLS = 'tools',
	WORKING_DIRECTORY = 'working-directory'
}

/** Pages of the phone's model picker: the models in reach and all of them. */
export enum ModelsSheetPage {
	ALL = 'all',
	ROOT = 'root'
}

/** Pages of the phone's settings sheet. */
export enum SettingsSheetPage {
	ADVANCED = 'advanced',
	ROOT = 'root',
	SECTION = 'section',
	// the tools views, which the add sheet draws as its Tools pages
	TOOL = 'tool',
	TOOL_GROUP = 'tool-group',
	TOOLS = 'tools'
}
