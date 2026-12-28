<script setup lang="ts">
import { useI18n } from 'vue-i18n'
const { t } = useI18n()
import { onMounted, inject, type Ref, computed, ref } from 'vue'
import { type TransferDataItem } from 'element-plus'
import type { PmsProductParam } from '@/types/product'
import { getSubjectListAllAPI } from '@/apis/subject'
import { getPrefrenceAreaListAllAPI } from '@/apis/prefrenceArea'
import type { ElTransferDataVo } from '@/types/common'

const props = defineProps({
  isEdit: {
    type: Boolean,
    default: false
  }
})

const emit = defineEmits(['prev-step', 'finish-commit'])

const compProductParam = inject('product-key') as Ref<PmsProductParam>

const subjectList = ref<ElTransferDataVo[]>([])
const prefrenceAreaList = ref<ElTransferDataVo[]>([])
const getSubjectList = async () => {
  const res = await getSubjectListAllAPI()
  subjectList.value = res.data.map(item => ({
    label: item.title,
    key: item.id
  }))
}
const getPrefrenceAreaList = async () => {
  const res = await getPrefrenceAreaListAllAPI()
  prefrenceAreaList.value = res.data.map(item => ({
    label: item.name,
    key: item.id
  }))
}

onMounted(() => {
  getSubjectList()
  getPrefrenceAreaList()
})

const selectSubject = computed({
  get: function () {
    return compProductParam.value.subjectProductRelationList?.map(item => item.subjectId!)
  },
  set: function (newValue) {
    compProductParam.value.subjectProductRelationList = []
    newValue?.forEach(item => {
      compProductParam.value.subjectProductRelationList!.push({ subjectId: item })
    })
  }
})

const selectPrefrenceArea = computed({
  get: function () {
    return compProductParam.value.prefrenceAreaProductRelationList?.map(item => item.prefrenceAreaId!)
  },
  set: function (newValue) {
    compProductParam.value.prefrenceAreaProductRelationList = []
    newValue?.forEach(item => {
      compProductParam.value.prefrenceAreaProductRelationList!.push({ prefrenceAreaId: item })
    })
  }
})

const filterMethod = (query: string, item: TransferDataItem) => {
  return item.label.indexOf(query) > -1
}

const handlePrev = () => {
  emit('prev-step')
}

const handleFinishCommit = async () => {
  emit('finish-commit', props.isEdit)
}
</script>

<template>
  <div style="margin-top: 50px">
    <el-form :model="compProductParam" ref="productRelationForm" label-width="120px" class="form-inner-container">
      <el-form-item :label="t('product.relatedSubject')">
        <el-transfer style="display: inline-block" filterable :filter-method="filterMethod" :filter-placeholder="t('promotion.enterSubjectName')"
          v-model="selectSubject" :titles="[t('product.available'), t('product.selected')]" :data="subjectList">
        </el-transfer>
      </el-form-item>
      <el-form-item :label="t('product.relatedPreferred')">
        <el-transfer style="display: inline-block" filterable :filter-method="filterMethod" :filter-placeholder="t('promotion.enterPreferredName')"
          v-model="selectPrefrenceArea" :titles="[t('product.available'), t('product.selected')]" :data="prefrenceAreaList">
        </el-transfer>
      </el-form-item>
      <el-form-item>
        <div style="width: 100%;text-align: center">
          <el-button @click="handlePrev">{{ t('product.prevAttrs') }}</el-button>
          <el-button type="primary" @click="handleFinishCommit">{{ t('product.finishSubmit') }}</el-button>
        </div>
      </el-form-item>
    </el-form>
  </div>
</template>

<style scoped></style>
