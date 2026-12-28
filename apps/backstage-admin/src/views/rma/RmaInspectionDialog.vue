<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { INSPECTION_RESULT } from './constants'

const { t } = useI18n()

const props = defineProps<{
  visible: boolean
  loading: boolean
}>()

const emit = defineEmits<{
  'update:visible': [value: boolean]
  submit: [form: {
    inspector: string
    result: string
    conclusion: string
    totalInspected: number
    totalPassed: number
    totalFailed: number
    remark: string
  }]
}>()

const INSPECTION_CONCLUSION = {
  NO_ISSUE: 'NO_ISSUE',
  MINOR_DEFECT: 'MINOR_DEFECT',
  MAJOR_DEFECT: 'MAJOR_DEFECT'
}

const inspectionForm = ref({
  inspector: '',
  result: INSPECTION_RESULT.PASS,
  conclusion: INSPECTION_CONCLUSION.NO_ISSUE,
  totalInspected: 0,
  totalPassed: 0,
  totalFailed: 0,
  remark: ''
})

const inspectionResultOptions = computed(() => [
  { label: t('rma.resultPass'), value: INSPECTION_RESULT.PASS },
  { label: t('rma.resultFail'), value: INSPECTION_RESULT.FAIL },
  { label: t('rma.resultPartial'), value: INSPECTION_RESULT.PARTIAL }
])

const inspectionConclusionOptions = computed(() => [
  { label: t('rma.conclusionNoIssue'), value: INSPECTION_CONCLUSION.NO_ISSUE },
  { label: t('rma.conclusionMinorDefect'), value: INSPECTION_CONCLUSION.MINOR_DEFECT },
  { label: t('rma.conclusionMajorDefect'), value: INSPECTION_CONCLUSION.MAJOR_DEFECT }
])

watch(() => props.visible, (val) => {
  if (val) {
    inspectionForm.value = {
      inspector: '',
      result: INSPECTION_RESULT.PASS,
      conclusion: INSPECTION_CONCLUSION.NO_ISSUE,
      totalInspected: 0,
      totalPassed: 0,
      totalFailed: 0,
      remark: ''
    }
  }
})
</script>

<template>
  <el-dialog
    :model-value="props.visible"
    :title="t('rma.recordInspection')"
    width="min(500px, calc(100vw - 32px))"
    :close-on-click-modal="false"
    @update:model-value="emit('update:visible', $event)"
  >
    <el-form :model="inspectionForm" label-width="120px">
      <el-form-item :label="t('rma.inspector')" required>
        <el-input v-model="inspectionForm.inspector" :placeholder="t('rma.enterInspector')" />
      </el-form-item>
      <el-form-item :label="t('rma.result')" required>
        <el-select v-model="inspectionForm.result">
          <el-option v-for="item in inspectionResultOptions" :key="item.value" :label="item.label" :value="item.value" />
        </el-select>
      </el-form-item>
      <el-form-item :label="t('rma.totalInspected')" required>
        <el-input-number v-model="inspectionForm.totalInspected" :min="0" :precision="0" />
      </el-form-item>
      <el-form-item :label="t('rma.totalPassed')" required>
        <el-input-number v-model="inspectionForm.totalPassed" :min="0" :precision="0" />
      </el-form-item>
      <el-form-item :label="t('rma.totalFailed')" required>
        <el-input-number v-model="inspectionForm.totalFailed" :min="0" :precision="0" />
      </el-form-item>
      <el-form-item :label="t('rma.conclusion')">
        <el-select v-model="inspectionForm.conclusion">
          <el-option v-for="item in inspectionConclusionOptions" :key="item.value" :label="item.label" :value="item.value" />
        </el-select>
      </el-form-item>
      <el-form-item :label="t('rma.remark')">
        <el-input v-model="inspectionForm.remark" type="textarea" :rows="2" />
      </el-form-item>
    </el-form>
    <template #footer>
      <el-button @click="emit('update:visible', false)">{{ t('common.cancel') }}</el-button>
      <el-button type="primary" :loading="props.loading" @click="emit('submit', inspectionForm)">{{ t('common.submit') }}</el-button>
    </template>
  </el-dialog>
</template>

<style scoped lang="scss">
@use '@/styles/breakpoints.scss' as bp;

@include bp.dialog-compact {
  :deep(.el-dialog) {
    width: 92% !important;
    max-width: 92% !important;
  }
}
</style>
