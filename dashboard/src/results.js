// Measured results, copied from docs/results/swarm-allocator.md (40 unseen maps).
// null hides the section on the Story page.
export const RESULTS = {
  title: 'Does working together help?',
  lead: 'We ran 40 new searches, on maps ZooGuard had never seen, and compared it with two simpler ways of flying the same five drones. The numbers show how much of the time the tiger had been seen within the last 10 minutes.',
  head: ['How the drones fly', 'Light tree cover', 'Medium', 'Dense'],
  rows: [
    ['ZooGuard swarm', '34%', '23%', '15%'],
    ['Go to the last sighting', '16%', '12%', '9%'],
    ['Fixed routes', '4%', '3%', '2%'],
  ],
  note: 'Dense forest is hard for everyone: even ZooGuard is out of contact most of the time there. How well heat cameras see through leaves is our assumption, so we show three levels. All results come from simulated searches.',
};
