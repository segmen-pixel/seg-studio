// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import js from "@eslint/js";
import tsPlugin from "@typescript-eslint/eslint-plugin";
import { defineConfig, globalIgnores } from "eslint/config";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";

// What is linted is the TypeScript under src/: `npm run lint` names the folder and this file names the
// extensions. The plain JavaScript beside it (this file, the Vite config, the e2e tools) is not linted.
export default defineConfig([
  globalIgnores(["dist/", "node_modules/", "**/*.js", "**/*.mjs", "**/*.cjs"]),
  {
    files: ["**/*.ts", "**/*.tsx"],
    extends: [js.configs.recommended, tsPlugin.configs["flat/recommended"]],
    plugins: { "react-hooks": reactHooks },
    languageOptions: {
      ecmaVersion: 2020,
      sourceType: "module",
      parserOptions: { ecmaFeatures: { jsx: true } },
      globals: { ...globals.browser, ...globals.es2020 },
    },
    rules: {
      // The two rules the plugin's recommended set was made of before it took in the React Compiler's rules.
      // Those are written for code the compiler transforms, which this is not; turning them on is its own
      // change, with the findings it brings read one by one.
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "warn",
      "@typescript-eslint/no-unused-vars": [
        "warn",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_", caughtErrorsIgnorePattern: "^_" },
      ],
      "@typescript-eslint/no-explicit-any": "warn",
      "@typescript-eslint/no-non-null-assertion": "off",
      "no-console": ["warn", { allow: ["warn", "error"] }],
      "prefer-const": "warn",
    },
  },
]);
