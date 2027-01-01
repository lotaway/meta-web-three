<script lang="ts" setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { type FormInstance, type FormRules } from 'element-plus'
import { generateCaptchaAPI, sendVerificationCodeAPI, registerDeveloperAPI, type CaptchaChallenge } from '@/apis/developer-portal'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()
const registerFormRef = ref<FormInstance>()
const loading = ref(false)
const sendingCode = ref(false)
const countdown = ref(0)
const captcha = ref<CaptchaChallenge | null>(null)
let disposed = false
let captchaRequestId = 0
let countdownTimer: number | undefined

onBeforeUnmount(() => {
  disposed = true
  captchaRequestId += 1
  if (countdownTimer !== undefined) window.clearInterval(countdownTimer)
})

const registerForm = reactive({
  name: '',
  email: '',
  phone: '',
  description: '',
  captchaToken: '',
  captchaAnswer: '',
  emailCode: '',
})

const buildProfileRules = (): FormRules<typeof registerForm> => ({
  name: [
    { required: true, trigger: 'blur', message: t('register.nameRequired') },
    { min: 2, max: 128, trigger: 'blur', message: t('register.nameLength') },
  ],
  email: [
    { required: true, trigger: 'blur', message: t('register.emailRequired') },
    { type: 'email', trigger: 'blur', message: t('register.emailInvalid') },
  ],
  phone: [
    { pattern: /^[0-9+\-\s]{6,32}$/, trigger: 'blur', message: t('register.phoneInvalid') },
  ],
  description: [
    { max: 1000, trigger: 'blur', message: t('register.descriptionTooLong') },
  ],
})

const buildVerificationRules = (): FormRules<typeof registerForm> => ({
  captchaAnswer: [
    { required: true, trigger: 'blur', message: t('register.captchaRequired') },
    { max: 8, trigger: 'blur', message: t('register.captchaTooLong') },
  ],
  emailCode: [
    { required: true, trigger: 'blur', message: t('register.emailCodeRequired') },
    { len: 6, trigger: 'blur', message: t('register.emailCodeLength') },
  ],
})

const registerRules = computed<FormRules<typeof registerForm>>(() => ({
  ...buildProfileRules(),
  ...buildVerificationRules(),
}))

onMounted(() => {
  refreshCaptcha()
})

async function refreshCaptcha() {
  const requestId = ++captchaRequestId
  try {
    const res = await generateCaptchaAPI()
    if (disposed || requestId !== captchaRequestId) return
    captcha.value = res.data
    registerForm.captchaToken = res.data.token
    registerForm.captchaAnswer = ''
  } catch (error: unknown) {
    if (!disposed && requestId === captchaRequestId) {
      console.error('Failed to refresh registration captcha:', error)
      ElMessage.error(t('register.captchaLoadFailed'))
    }
  }
}

function startCountdown() {
  if (countdownTimer !== undefined) window.clearInterval(countdownTimer)
  countdown.value = 60
  countdownTimer = window.setInterval(() => {
    countdown.value -= 1
    if (countdown.value <= 0 && countdownTimer !== undefined) {
      window.clearInterval(countdownTimer)
      countdownTimer = undefined
    }
  }, 1000)
}

async function validateRegistrationEmail() {
  if (!registerFormRef.value) return false
  try {
    await registerFormRef.value.validateField('email')
    return true
  } catch {
    return false
  }
}

async function sendVerificationCode() {
  if (sendingCode.value || countdown.value > 0 || !await validateRegistrationEmail()) return
  sendingCode.value = true
  try {
    await sendVerificationCodeAPI(registerForm.email.trim())
    if (disposed) return
    ElMessage.success(t('register.codeSent'))
    startCountdown()
  } catch (error: unknown) {
    if (!disposed) {
      console.error('Failed to send developer registration code:', error)
      ElMessage.error(t('register.codeSendFailed'))
    }
  } finally {
    if (!disposed) sendingCode.value = false
  }
}

function buildRegisterPayload() {
  return {
    name: registerForm.name.trim(),
    email: registerForm.email.trim(),
    phone: registerForm.phone.trim(),
    description: registerForm.description.trim(),
    captchaToken: registerForm.captchaToken,
    captchaAnswer: registerForm.captchaAnswer.trim().toUpperCase(),
    emailCode: registerForm.emailCode.trim(),
  }
}

async function submitRegistration() {
  await registerDeveloperAPI(buildRegisterPayload())
  ElMessage.success(t('register.submitted'))
  router.push({ path: '/login' })
}

async function handleRegister() {
  if (loading.value || !registerFormRef.value) return
  try {
    await registerFormRef.value.validate()
  } catch {
    return
  }
  loading.value = true
  try {
    await submitRegistration()
  } catch (error: unknown) {
    if (!disposed) {
      void refreshCaptcha()
      console.error('Failed to submit developer registration:', error)
      ElMessage.error(t('register.submitFailed'))
    }
  } finally {
    if (!disposed) loading.value = false
  }
}
</script>

<template>
  <div>
    <el-card class="register-form-layout">
      <template #header>
        <div class="register-title">{{ t('common.devRegister') }}</div>
      </template>
      <el-form :model="registerForm" :rules="registerRules" ref="registerFormRef" label-position="left">
        <el-form-item prop="name">
          <el-input name="name" v-model="registerForm.name"  :placeholder="t('register.namePlaceholder')" />
        </el-form-item>
        <el-form-item prop="email">
          <el-input name="email" v-model="registerForm.email"  :placeholder="t('register.emailPlaceholder')" />
        </el-form-item>
        <el-form-item prop="phone">
          <el-input name="phone" v-model="registerForm.phone"  :placeholder="t('register.phonePlaceholder')" />
        </el-form-item>
        <el-form-item prop="description">
          <el-input name="description" type="textarea" :rows="2" v-model="registerForm.description"  :placeholder="t('register.descriptionPlaceholder')" />
        </el-form-item>
        <el-form-item prop="captchaAnswer">
          <el-input name="captchaAnswer" v-model="registerForm.captchaAnswer"  :placeholder="t('register.captchaPlaceholder')" @keyup.enter="handleRegister">
            <template #append>
              <img
                v-if="captcha"
                class="captcha-image"
                :src="captcha.image"
                :alt="t('register.captchaImageAlt')"
                :title="t('common.clickRefresh')"
                @click="refreshCaptcha"
              />
              <el-button v-else link @click="refreshCaptcha">{{ t('register.refreshCaptcha') }}</el-button>
            </template>
          </el-input>
        </el-form-item>
        <el-form-item prop="emailCode">
          <el-input name="emailCode" v-model="registerForm.emailCode"  :placeholder="t('register.emailCodePlaceholder')" @keyup.enter="handleRegister">
            <template #append>
              <el-button :loading="sendingCode" :disabled="countdown > 0" @click="sendVerificationCode">
                {{ countdown > 0 ? `${countdown}s` : t('common.getCode') }}
              </el-button>
            </template>
          </el-input>
        </el-form-item>
        <el-form-item>
          <el-button style="width: 45%" type="primary" :loading="loading" @click="handleRegister">
            {{ t('register.submit') }}
          </el-button>
          <el-button style="width: 30%" @click="router.push({ path: '/login' })">{{ t('register.backToLogin') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>
  </div>
</template>

<style scoped>
.register-form-layout {
  position: relative;
  width: min(420px, calc(100vw - 32px));
  margin: clamp(24px, 8vh, 80px) auto 24px;
  border-top: 10px solid #409EFF;
}
.register-title {
  text-align: center;
  font-size: 16px;
  font-weight: bold;
}
.captcha-image {
  display: block;
  height: 28px;
  cursor: pointer;
}
</style>