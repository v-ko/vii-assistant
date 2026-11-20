import { DeviceIdentity } from "sivkit/peers/identity";

// Both sides seal their setup messages with this label, so it must stay the same on both.
export const loadIdentity = () => DeviceIdentity.load("vii-phone setup messages");
