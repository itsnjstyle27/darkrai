export interface ExampleGroup {
  title: string;
  prompts: string[];
}

/** Things to try that work without any file, or with the files in examples/. */
export const EXAMPLES: ExampleGroup[] = [
  { title: 'Quick sums', prompts: ['15% of 2400', '72 times 6, then add 35', 'remainder of 63/8', '100 + 200; then double it'] },
  { title: 'Lists', prompts: ['average of 12, 18, 25', 'median of 31, 12, 18, 7, 24', 'which are prime? 31, 12, 11, 4, 7'] },
  {
    title: 'Word problems',
    prompts: [
      'John has 5 apples and buys 3 bags with 4 apples each. How many now?',
      'Riya buys 7 pens at 12 rupees each and pays with a 100 rupee note. How much change?',
    ],
  },
  { title: 'Your tables', prompts: ['total revenue by region', 'which branch has the best cgpa?', 'sales in south', 'top 3 by revenue'] },
  { title: 'Your documents', prompts: ['how many days of annual leave?', "how long does Aurora's battery last?", 'learning budget'] },
  { title: 'More', prompts: ['2400 * 0.18 and save a report of the result', 'Search for the capital of Australia'] },
];
