import { startLink } from "./link";

// vii shows the console lines as the phone status. It stops the link by deleting the page.
const log = (line: string) => console.log(line);
startLink(log).catch((error) => log(`error: ${error}`));
