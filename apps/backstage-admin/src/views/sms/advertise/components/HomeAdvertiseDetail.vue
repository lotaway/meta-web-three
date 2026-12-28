<script setup lang="ts">
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import SingleUpload from '@/components/Upload/singleUpload.vue'
import { homeAdvertiseCreateAPI, getHomeAdvertiseByIdAPI, homeAdvertiseUpdateAPI } from '@/apis/homeAdvertise'
import type { SmsHomeAdvertise } from '@/types/homeAdvertist'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

// Get route object
const router = useRouter()
const route = useRoute()

// Define properties
const props = defineProps({
  // Whether in edit mode
  isEdit: {
    type: Boolean,
    default: false
  }
})

// Default carousel ad, used when creating
const defaultHomeAdvertise: SmsHomeAdvertise = {
  name: '',
  type: 1,
  status: 0,
  sort: 0
}
// Define carousel ad object
const homeAdvertise = ref<SmsHomeAdvertise>({ ...defaultHomeAdvertise })
const advertiseId = computed(() => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
let disposed = false
// Carousel ad position
const typeOptions = computed(() => [
  {
    label: t('promotion.adTypePcHome'),
    value: 0
  },
  {
    label: t('promotion.adTypeAppHome'),
    value: 1
  }
])
// Carousel ad form component ref
const homeAdvertiseFrom = ref<FormInstance>()
// Carousel ad form validation rules
const rules = reactive<FormRules<SmsHomeAdvertise>>({
  name: [
    { required: true, message: t('promotion.adNameRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('promotion.adNameLength'), trigger: 'blur' }
  ],
  url: [
    { required: true, message: t('promotion.adLinkRequired'), trigger: 'blur' }
  ],
  startTime: [
    { required: true, message: t('promotion.adStartTimeRequired'), trigger: 'blur' }
  ],
  endTime: [
    { required: true, message: t('promotion.adEndTimeRequired'), trigger: 'blur' }
  ],
  pic: [
    { required: true, message: t('promotion.adImageRequired'), trigger: 'blur' }
  ]
})

// Fetch data on page load
onMounted(async () => {
  if (!props.isEdit) {
    homeAdvertise.value = { ...defaultHomeAdvertise }
    return
  }
  const id = advertiseId.value
  if (!id) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  try {
    const res = await getHomeAdvertiseByIdAPI(id)
    if (!disposed) homeAdvertise.value = res.data
  } catch (error: unknown) {
    if (!disposed) {
      console.error('Failed to load home advertisement:', error)
      ElMessage.error(t('message.operationFailed'))
      router.back()
    }
  }
})

onBeforeUnmount(() => {
  disposed = true
})

const saveHomeAdvertise = async () => {
  if (props.isEdit) {
    const id = advertiseId.value
    if (!id) throw new Error(t('message.operationFailed'))
    await homeAdvertiseUpdateAPI(id, homeAdvertise.value)
    homeAdvertiseFrom.value?.resetFields()
    return t('message.modifySuccess')
  }
  await homeAdvertiseCreateAPI(homeAdvertise.value)
  homeAdvertiseFrom.value?.resetFields()
  homeAdvertise.value = { ...defaultHomeAdvertise }
  return t('message.createSuccess')
}

// Submit form
const onSubmit = async () => {
  if (!homeAdvertiseFrom.value) return
  const valid = await homeAdvertiseFrom.value.validate().catch(() => false)
  if (!valid) {
    ElMessage.error(t('promotion.validationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmSubmit'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm advertisement submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    ElMessage.success(await saveHomeAdvertise())
    if (props.isEdit) router.back()
  } catch (error: unknown) {
    console.error('Failed to save home advertisement:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

// Reset form
const resetForm = () => {
  if (homeAdvertiseFrom.value) {
    homeAdvertiseFrom.value.resetFields()
    homeAdvertise.value = { ...defaultHomeAdvertise }
  }
}
</script>

<template>
  <el-card class="form-container" shadow="never">
    <el-form ref="homeAdvertiseFrom" :model="homeAdvertise" :rules="rules" label-width="150px">
      <el-form-item :label="t('promotion.adName')" prop="name">
        <el-input v-model="homeAdvertise.name" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.adPosition')">
        <el-select v-model="homeAdvertise.type">
          <el-option v-for="type in typeOptions" :key="type.value" :label="type.label" :value="type.value">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('mes.productionTask.startTime')" prop="startTime">
        <el-date-picker type="datetime" :placeholder="t('payment.reconciliation.date.placeholder')" v-model="homeAdvertise.startTime"></el-date-picker>
      </el-form-item>
      <el-form-item :label="t('promotion.expireTime')" prop="endTime">
        <el-date-picker type="datetime" :placeholder="t('payment.reconciliation.date.placeholder')" v-model="homeAdvertise.endTime"></el-date-picker>
      </el-form-item>
      <el-form-item :label="t('promotion.onOff')">
        <el-radio-group v-model="homeAdvertise.status">
          <el-radio :label="0">{{ t('cs.agents.offline') }}</el-radio>
          <el-radio :label="1">{{ t('cs.agents.online') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item :label="t('promotion.adImage')">
        <single-upload v-model="homeAdvertise.pic"></single-upload>
      </el-form-item>
      <el-form-item :label="t('product.sort')">
        <el-input v-model="homeAdvertise.sort" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.adLink')" prop="url">
        <el-input v-model="homeAdvertise.url" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.adRemark')">
        <el-input class="input-width" type="textarea" :rows="5" :placeholder="t('oms.order.list.notePlaceholder')" v-model="homeAdvertise.note">
        </el-input>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="onSubmit()">{{ t('common.submit') }}</el-button>
        <el-button v-if="!props.isEdit" @click="resetForm()">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped>
.input-width {
  width: 70%;
}
</style>
