import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/RL-tunes-LR',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: "RL-tunes-LR",
      description: "Can an agent learn to set the learning rate while a neural network trains?",
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/RL-tunes-LR' }],
      customCss: [
        '@fontsource-variable/stix-two-text/wght.css',
        '@fontsource-variable/stix-two-text/wght-italic.css',
        '@fontsource-variable/ibm-plex-sans/wght.css',
        '@fontsource/ibm-plex-mono/400.css',
        'katex/dist/katex.min.css',
        './src/styles/report.css',
      ],
      sidebar: [
        {
          label: "Report", translations: { fr: "Rapport" },
          items: [
            { label: "Summary", translations: { fr: "Résumé" }, slug: "index" },
            { label: "1  The method", translations: { fr: "1  La méthode" }, slug: "report/method" },
            { label: "2  Training the agents", translations: { fr: "2  L’entraînement des agents" }, slug: "report/training" },
            { label: "3  Results", translations: { fr: "3  Résultats" }, slug: "report/results" },
            { label: "4  Discussion", translations: { fr: "4  Discussion" }, slug: "report/discussion" },
          ],
        },
        {
          label: "Using the project", translations: { fr: "Utiliser le projet" },
          items: [
            { label: "Install and run", translations: { fr: "Installer et lancer" }, slug: "guide/install" },
            { label: "Code", translations: { fr: "Code" }, slug: "guide/code" },
          ],
        },
      ],
    }),
  ],
});
