/** @type {import('tailwindcss').Config} */
export default {
    content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
    darkMode: "class",
    theme: {
        extend: {
            fontFamily: {
                sans: ["'DM Sans'", "sans-serif"],
                display: ["'Syne'", "sans-serif"],
            },
            colors: {
                brand: {
                    50: "#f0f9ff",
                    100: "#e0f2fe",
                    400: "#38bdf8",
                    500: "#0ea5e9",
                    600: "#0284c7",
                    700: "#0369a1",
                    900: "#0c4a6e",
                },
                churn: "#ef4444",
                safe: "#22c55e",
                warn: "#f59e0b",
            },
            backdropBlur: { xs: "2px" },
            animation: {
                "fade-in": "fadeIn 0.5s ease forwards",
                "slide-up": "slideUp 0.4s ease forwards",
                "pulse-slow": "pulse 3s infinite",
            },
            keyframes: {
                fadeIn: { from: { opacity: 0 }, to: { opacity: 1 } },
                slideUp: { from: { opacity: 0, transform: "translateY(20px)" }, to: { opacity: 1, transform: "translateY(0)" } },
            },
        },
    },
    plugins: [],
};