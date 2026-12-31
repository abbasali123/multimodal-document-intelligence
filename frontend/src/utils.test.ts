import { confTone, daysLeft, label, pct } from "./utils";

test("pct and label", () => {
  expect(pct(0.934)).toBe("93%");
  expect(pct(null)).toBe("–");
  expect(label("needs_review")).toBe("needs review");
});
test("confTone thresholds mirror the routing bar", () => {
  expect(confTone(0.9)).toBe("good");
  expect(confTone(0.89)).toBe("warn");
  expect(confTone(0.5)).toBe("bad");
});
test("daysLeft never goes negative", () => {
  expect(daysLeft(1000, 1000 + 86400 * 3)).toBe(0);
  expect(daysLeft(1000 + 86400 * 2, 1000)).toBe(2);
});
