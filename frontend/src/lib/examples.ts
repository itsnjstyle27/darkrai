export interface Example {
  group: string;
  prompt: string;
  note?: string;
}

export const EXAMPLES: Example[] = [
  { group: 'Math', prompt: 'Compute 72 times 6, then add 35' },
  { group: 'Math', prompt: 'Take 12.5 percent of 9600, then subtract 140' },
  { group: 'Math', prompt: 'What is the remainder of 63/8' },
  { group: 'Math', prompt: 'John has 5 apples. He buys 3 bags with 4 apples each. How many apples does he have now?', note: 'Word problem' },
  { group: 'Math', prompt: 'A shop sells pens at 12 rupees each. Riya buys 7 pens and pays with a 100 rupee note. How much change does she get?', note: 'Word problem' },
  { group: 'Lists', prompt: 'Which entries are prime numbers? 31, 12, 11, 4, 7' },
  { group: 'Lists', prompt: 'Find the median of these samples: 31, 12, 18, 7, 24' },
  { group: 'Data', prompt: 'What is the total revenue by region in the sales dataset?', note: 'sales.csv' },
  { group: 'Data', prompt: 'What is the average cgpa by branch in the students dataset?', note: 'students.csv' },
  { group: 'Documents', prompt: 'How many days of paid annual leave do employees get?', note: 'Uploaded documents' },
  { group: 'Documents', prompt: "How long does Aurora's battery last on a full charge?", note: 'Uploaded documents' },
  { group: 'Multi-step', prompt: 'Calculate 100 + 200; then double it' },
  { group: 'Multi-step', prompt: 'Compute 72 times 6, then add 35; find the median of 31, 12, 18, 7, 24' },
  { group: 'Approval', prompt: 'Calculate 2400 * 0.18 and save a report of the result', note: 'Pauses for approval' },
  { group: 'Web', prompt: 'Search for the capital of Australia', note: 'Needs network access' },
];

export const DEFAULT_GOAL = 'Compute 72 times 6, then add 35; find the median of 31, 12, 18, 7, 24';
