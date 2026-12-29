<script setup lang="ts">
import { useI18n } from 'vue-i18n'
const { t } = useI18n()
import { computed, onMounted, onBeforeUnmount, inject, type Ref } from 'vue'
import { ElMessage } from 'element-plus'
import { getMemberLevelListAPI } from '@/apis/memberLevel'
import type { PmsProductParam } from '@/types/product'

const emit = defineEmits(['prev-step', 'next-step'])

const compProductParam = inject('product-key') as Ref<PmsProductParam>
let disposed = false

const getMemberLevelList = async () => {
  try {
    const response = await getMemberLevelListAPI({ defaultStatus: 0 })
    if (disposed) return
    const existingPrices = new Map(
      (compProductParam.value.memberPriceList ?? []).map(item => [item.memberLevelId, item.memberPrice])
    )
    compProductParam.value.memberPriceList = response.data.map(item => ({
      memberLevelId: item.id,
      memberLevelName: item.name,
      memberPrice: existingPrices.get(item.id) ?? 0
    }))
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to load member levels:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

onMounted(() => {
  void getMemberLevelList()
})

onBeforeUnmount(() => {
  disposed = true
})

const isDisabledDate = (time: Date) => {
  return time.getTime() < Date.now()
}

const selectServiceList = computed({
  get() {
    if (!compProductParam.value.serviceIds) return []
    return compProductParam.value.serviceIds.split(',').map(Number).filter(Number.isSafeInteger)
  },
  set(newValue: number[]) {
    compProductParam.value.serviceIds = newValue?.join(',') ?? ''
  }
})

const handleRemoveProductLadder = (index: number) => {
  const productLadderList = compProductParam.value.productLadderList
  if (!productLadderList) return
  if (productLadderList.length === 1) {
    productLadderList.pop()
    productLadderList.push({
      count: 0,
      discount: 0,
      price: 0
    })
  } else {
    productLadderList.splice(index, 1)
  }
}

const handleAddProductLadder = () => {
  const productLadderList = compProductParam.value.productLadderList
  if (productLadderList && productLadderList.length < 3) {
    productLadderList.push({
      count: 0,
      discount: 0,
      price: 0
    })
  } else {
    ElMessage({
      message: t('pms.productAttr.maxPromotionRows'),
      type: 'warning'
    })
  }
}

const handleRemoveFullReduction = (index: number) => {
  const fullReductionList = compProductParam.value.productFullReductionList
  if (!fullReductionList) return
  if (fullReductionList.length === 1) {
    fullReductionList.pop()
    fullReductionList.push({
      fullPrice: 0,
      reducePrice: 0
    })
  } else {
    fullReductionList.splice(index, 1)
  }
}

const handleAddFullReduction = () => {
  const fullReductionList = compProductParam.value.productFullReductionList
  if (fullReductionList && fullReductionList.length < 3) {
    fullReductionList.push({
      fullPrice: 0,
      reducePrice: 0
    })
  } else {
    ElMessage({
      message: t('pms.productAttr.maxPromotionRows'),
      type: 'warning'
    })
  }
}

const handlePrev = () => {
  emit('prev-step')
}

const handleNext = () => {
  emit('next-step')
}
</script>

<template>
  <div class="product-sale-container">
    <el-form :model="compProductParam" label-width="120px" class="form-inner-container product-sale-form">
      <el-form-item :label="t('product.giftPoints')">
        <el-input v-model="compProductParam.giftPoint"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.giftGrowth')">
        <el-input v-model="compProductParam.giftGrowth"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.pointLimit')">
        <el-input v-model="compProductParam.usePointLimit"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.previewProduct')">
        <el-switch v-model="compProductParam.previewStatus" :active-value="1" :inactive-value="0">
        </el-switch>
      </el-form-item>
      <el-form-item :label="t('product.productOnSale')">
        <el-switch v-model="compProductParam.publishStatus" :active-value="1" :inactive-value="0">
        </el-switch>
      </el-form-item>
      <el-form-item :label="t('product.recommend')">
        <span style="margin-right: 10px">{{ t('product.new') }}</span>
        <el-switch v-model="compProductParam.newStatus" :active-value="1" :inactive-value="0">
        </el-switch>
        <span style="margin-left: 10px;margin-right: 10px">{{ t('product.recommended') }}</span>
        <el-switch v-model="compProductParam.recommandStatus" :active-value="1" :inactive-value="0">
        </el-switch>
      </el-form-item>
      <el-form-item :label="t('product.serviceGuarantee')">
        <el-checkbox-group v-model="selectServiceList">
          <el-checkbox :label="1">{{ t('product.easyReturn') }}</el-checkbox>
          <el-checkbox :label="2">{{ t('product.fastRefund') }}</el-checkbox>
          <el-checkbox :label="3">{{ t('product.freeShipping') }}</el-checkbox>
        </el-checkbox-group>
      </el-form-item>
      <el-form-item :label="t('product.detailTitle')">
        <el-input v-model="compProductParam.detailTitle"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.detailDesc')">
        <el-input v-model="compProductParam.detailDesc"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.keywords')">
        <el-input v-model="compProductParam.keywords"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.remark')">
        <el-input v-model="compProductParam.note" type="textarea" :autoSize="true"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.selectPromoType')">
        <el-radio-group v-model="compProductParam.promotionType">
          <el-radio-button :label="0">{{ t('product.noPromo') }}</el-radio-button>
          <el-radio-button :label="1">{{ t('product.specialPromo') }}</el-radio-button>
          <el-radio-button :label="2">{{ t('product.memberPrice') }}</el-radio-button>
          <el-radio-button :label="3">{{ t('product.tierPrice') }}</el-radio-button>
          <el-radio-button :label="4">{{ t('product.discountPrice') }}</el-radio-button>
        </el-radio-group>
      </el-form-item>
      <el-form-item v-show="compProductParam.promotionType === 1">
        <div>
          <div>
            {{ t('mes.productionTask.startTime') }}
            <el-date-picker v-model="compProductParam.promotionStartTime" type="datetime"
              :disabled-date="isDisabledDate" :placeholder="t('product.selectStartTime')">
            </el-date-picker>
          </div>
          <div class="littleMargin">
            {{ t('mes.productionTask.endTime') }}
            <el-date-picker v-model="compProductParam.promotionEndTime" type="datetime" :disabled-date="isDisabledDate"
              :placeholder="t('product.selectEndTime')">
            </el-date-picker>
          </div>
          <div class="littleMargin">
            {{ t('product.promoPrice') }}
            <el-input class="promotion-price-input" v-model="compProductParam.promotionPrice" :placeholder="t('product.enterPromoPrice')"></el-input>
          </div>
        </div>
      </el-form-item>
      <el-form-item v-show="compProductParam.promotionType === 2">
        <div>
          <div v-for="(item, index) in compProductParam.memberPriceList" :class="{ littleMargin: index !== 0 }"
            :key="item.id">
            {{ item.memberLevelName }}：
            <el-input v-model="item.memberPrice" class="member-price-input"></el-input>
          </div>
        </div>
      </el-form-item>
      <el-form-item v-show="compProductParam.promotionType === 3">
        <el-table :data="compProductParam.productLadderList" class="promotion-table" border>
          <el-table-column :label="t('mes.scheduling.quantity')" align="center" width="120">
            <template #default="scope">
              <el-input v-model="scope.row.count"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.discountRate')" align="center" width="120">
            <template #default="scope">
              <el-input v-model="scope.row.discount"></el-input>
            </template>
          </el-table-column>
          <el-table-column align="center" :label="t('pms.productAttr.actions')">
            <template #default="scope">
              <el-button type="text" @click="handleRemoveProductLadder(scope.$index)">{{ t('common.delete') }}</el-button>
              <el-button type="text" @click="handleAddProductLadder()">{{ t('common.add') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form-item>
      <el-form-item v-show="compProductParam.promotionType === 4">
        <el-table :data="compProductParam.productFullReductionList" class="promotion-table" border>
          <el-table-column :label="t('pms.productAttr.fullPrice')" align="center" width="120">
            <template #default="scope">
              <el-input v-model="scope.row.fullPrice"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.reducePrice')" align="center" width="120">
            <template #default="scope">
              <el-input v-model="scope.row.reducePrice"></el-input>
            </template>
          </el-table-column>
          <el-table-column align="center" :label="t('pms.productAttr.actions')">
            <template #default="scope">
              <el-button type="text" @click="handleRemoveFullReduction(scope.$index)">{{ t('common.delete') }}</el-button>
              <el-button type="text" @click="handleAddFullReduction()">{{ t('common.add') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form-item>
      <el-form-item>
        <div class="step-actions">
          <el-button @click="handlePrev">{{ t('pms.productAttr.previousProductInfo') }}</el-button>
          <el-button type="primary" @click="handleNext">{{ t('pms.productAttr.nextProductAttributes') }}</el-button>
        </div>
      </el-form-item>
    </el-form>
  </div>
</template>

<style scoped>
.product-sale-container {
  margin-top: 32px;
}

.promotion-table {
  width: 100%;
  max-width: 800px;
}

.promotion-price-input {
  width: 220px;
}

.member-price-input {
  width: 200px;
}

.littleMargin {
  margin-top: 10px
}
@media (max-width: 768px) {
  .product-sale-container {
    margin-top: 16px;
  }

  .product-sale-form :deep(.el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  .product-sale-form :deep(.el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  .product-sale-form :deep(.el-form-item__content) {
    margin-left: 0 !important;
    width: 100%;
  }

  .promotion-price-input,
  .member-price-input {
    width: 100%;
    max-width: 220px;
  }

  .step-actions {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .step-actions :deep(.el-button) {
    width: 100%;
    margin-left: 0;
  }
}
</style>
