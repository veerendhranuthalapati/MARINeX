/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        display: ['TASA Orbiter', 'sans-serif'],
        heading: ['TASA Orbiter', 'sans-serif'],
        sans: ['Inter', 'Plus Jakarta Sans', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      colors: {
        mx: {
          bg: '#ffffff',
          surface: '#ffffff',
          panel: '#f5f5f5',
          elevated: '#ececec',
          selected: '#fffa8d',
          primary: '#141414',
          primaryHover: '#333333',
          accent: '#141414',
          sand: '#141414',
          text: '#000000',
          secondary: '#454545',
          muted: '#666666',
          border: '#cccccc',
          borderActive: '#141414',
          success: '#246746',
          warning: '#775600',
          danger: '#a13333',
        },
      },
    },
  },
  plugins: [],
};
