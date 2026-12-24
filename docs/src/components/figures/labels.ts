/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  'Network in training': 'Réseau en entraînement', 'accuracy, by epoch': 'exactitude par époque', Agent: 'Agent', 'reads 22 numbers': 'lit 22 nombres',
  'losses, accuracies, rate, past choices': 'pertes, exactitudes, taux, choix passés', 'picks one multiplier': 'choisit un multiplicateur',
  'progress and reward': 'progrès et récompense', 'new learning rate': 'nouveau taux', 'once per epoch': 'à chaque époque',
  'One episode is one complete training of a new network, 20 epochs here.': 'Un épisode est l’entraînement complet d’un nouveau réseau, ici 20 époques.',
  'The agent keeps what it learned and starts again with the next network.': 'L’agent garde ce qu’il a appris et recommence avec le réseau suivant.',
  '× 1.5 every epoch': '× 1,5 par époque', '× 0.5 every epoch': '× 0,5 par époque', '× 1, no change': '× 1, inchangé', epoch: 'époque', 'learning rate': 'taux d’apprentissage',
  '10%, guessing': '10 %, au hasard', 'training episode': 'épisode d’entraînement', 'validation accuracy, %': 'exactitude de validation, %',
  'final accuracy, %': 'exactitude finale, %', 'total reward': 'récompense totale', 'training failed': 'entraînement raté', 'training worked': 'entraînement réussi',
  'PPO episode': 'épisode PPO', 'DQN episode': 'épisode DQN',
  Random: 'Hasard', 'Each line is one': 'Chaque ligne est', 'new network.': 'un nouveau réseau.', 'Across: epoch': 'Horizontal : époque', 'Up: learning rate': 'Vertical : taux',
  '10% every time': '10 % à chaque fois', 'mean, %': 'moyenne, %', 'accuracy on test images, %': 'exactitude sur les images de test, %',
};
export const same = /^(?:[a-c]|PPO|DQN|Constant|StepLR|Cosine|Plateau|× 1)$/;
export const patterns: [RegExp, string][] = [[/^× (\d)\.(\d)$/, '× $1,$2'], [/^mean reward (\d)\.(\d+)$/, 'récompense moyenne $1,$2']];
export const altFr: Record<number, string> = {
  1: 'Une boucle. Le réseau s’entraîne une époque et transmet ses progrès. L’agent les lit, choisit un multiplicateur, et le taux d’apprentissage change avant l’époque suivante.',
  2: 'Taux d’apprentissage sur une échelle logarithmique pendant 20 époques. Répéter le plus grand multiplicateur le multiplie par mille en 17 époques ; répéter le plus petit le divise par mille en 10.',
  3: 'Exactitude de validation après chacun des 60 épisodes. PPO reste proche de 75 %. DQN part de 75 % puis se dégrade après l’épisode 25.',
  4: 'Chaque point est un entraînement. Ceux qui finissent à 10 % reçoivent encore l’essentiel de la récompense de ceux qui dépassent 70 %.',
  5: 'Taux d’apprentissage pendant les tests, sur une échelle logarithmique, pour sept méthodes et huit réseaux chacune.',
  6: 'Exactitude sur les images de test pour sept méthodes, huit réseaux chacune, avec la moyenne de chaque groupe.',
};
