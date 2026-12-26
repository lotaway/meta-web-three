import { createApp } from 'vue'
import App from './App.vue'
import { createPinia } from 'pinia'
import router from './router'
import '@/styles/index.scss'
import 'normalize.css/normalize.css'
import { setupSvgIcon } from './icons'
import 'virtual:svg-icons-register'
import '@/router/guard'
import piniaPluginPersistedstate from 'pinia-plugin-persistedstate'
import i18n from '@/locales'

const app = createApp(App)
const pinia = createPinia()

pinia.use(piniaPluginPersistedstate)

app.use(pinia)

app.use(router)

app.use(i18n)

setupSvgIcon(app)
app.mount('#app')
