import {defineConfig} from 'vite';
import {fileURLToPath} from 'node:url';
export default defineConfig({base:'./',worker:{format:'es'},build:{outDir:'dist',rollupOptions:{input:{main:fileURLToPath(new URL('./index.html',import.meta.url)),boxing:fileURLToPath(new URL('./boxing.html',import.meta.url))}}}});
