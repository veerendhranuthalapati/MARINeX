/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        display: ['Syne', 'sans-serif'],
        heading: ['Space Grotesk', 'sans-serif'],
        sans: ['Inter', 'Plus Jakarta Sans', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      colors: {
        mx: {
          bg: '#1E1E1C',
          surface: '#252522',
          panel: '#2A2A27',
          elevated: '#30302C',
          selected: '#2C3138',
          primary: '#2F6BFF',
          primaryHover: '#2557CC',
          accent: '#2F6BFF',
          sand: '#D8CBB3',
          text: '#F4F1EA',
          secondary: '#D8CBB3',
          muted: '#9A958C',
          border: 'rgba(216, 203, 179, 0.14)',
          borderActive: 'rgba(47, 107, 255, 0.55)',
          success: '#3D9A6B',
          warning: '#C9A227',
          danger: '#C75C5C',
        },
      },
    },
  },
  plugins: [],
};
