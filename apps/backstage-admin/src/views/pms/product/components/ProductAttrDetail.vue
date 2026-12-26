<script setup lang="ts"><script setup lang="ts">
import { ref, inject, type Ref } from 'vue'
import type { FormInstance } from 'element-plus'
import SingleUpload from '@/components/Upload/singleUpload.vue'
import MultiUpload from '@/components/Upload/multiUpload.vue'
import Tinymce from '@/components/Tinymce/index.vue'
import type { PmsProductParam } from '@/types/product'
import { useProductAttrDetail } from './useProductAttrDetail'

const props = defineProps({
  isEdit: {
    type: Boolean,
    default: false
  }
})
const emit = defineEmits(['prev-step', 'next-step'])
const compProductParam = inject('product-key') as Ref<PmsProductParam>
const productAttrForm = ref<FormInstance>()

const {
  t,
  state,
  productId,
  getProductAttrCateList,
  hasAttrPic,
  selectProductPics,
  handleEditCreated,
  buildSelectProductAttr,
  buildSelectProductParam,
  getProductAttrList,
  getEditAttrOptions,
  getEditAttrValues,
  getEditParamValue,
  handleProductAttrChange,
  getInputListArr,
  showAttrWarning,
  handleAddProductAttrValue,
  handleRemoveProductAttrValue,
  getProductSkuSp,
  handleRefreshProductSkuList,
  syncSkuPrice,
  syncSkuStock,
  handleSyncProductSkuPrice,
  handleSyncProductSkuStock,
  makeSkuPair,
  pushSkuCombination,
  fillSkuListForOneAttr,
  fillSkuListForTwoAttrs,
  appendThirdAttrSkus,
  fillSkuListForThreeAttrs,
  refreshProductSkuList,
  refreshProductAttrPics,
  getProductSkuPic,
  mergeProductAttrValue,
  mergeProductAttrPics,
  getOptionStr,
  handleRemoveProductSku,
  getParamInputList,
  handlePrev,
  handleNext
} = useProductAttrDetail(props.isEdit, emit, compProductParam, productAttrForm)
</script>

<template>
  <div style="margin-top: 50px">
    <el-form :model="compProductParam" ref="productAttrForm" label-width="120px" class="form-inner-container">
      <el-form-item :label="t('product.attrType')">
        <el-select v-model="compProductParam.productAttributeCategoryId" :placeholder="t('product.selectAttrType')"
          @change="handleProductAttrChange">
          <el-option v-for="item in state.productAttributeCategoryOptions" :key="item.value" :label="item.label"
            :value="item.value">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('product.specification')">
        <el-card shadow="never" class="cardBg">
          <div v-for="(productAttr, idx) in state.selectProductAttr" :key="'productAttr' + idx">
            {{ productAttr.name }}：
            <el-checkbox-group v-if="productAttr.handAddStatus === 0" v-model="state.selectProductAttr[idx]!.values">
              <el-checkbox v-for="item in getInputListArr(productAttr.inputList!)" :label="item" :key="item"
                class="littleMarginLeft"></el-checkbox>
            </el-checkbox-group>
            <div v-else>
              <el-checkbox-group v-model="state.selectProductAttr[idx]!.values">
                <div v-for="(item, index) in state.selectProductAttr[idx]!.options" style="display: inline-flex;"
                  class="littleMarginLeft" :key="'optons' + index">
                  <el-checkbox :label="item" :key="item"></el-checkbox>
                  <el-button type="primary" link class="littleMarginLeft"
                    @click="handleRemoveProductAttrValue(idx, index)">{{ t('common.delete') }}
                  </el-button>
                </div>
              </el-checkbox-group>
              <el-input v-model="state.addProductAttrValue" style="width: 160px;margin-left: 10px" clearable></el-input>
              <el-button class="littleMarginLeft" @click="handleAddProductAttrValue(idx)">{{ t('product.increase') }}</el-button>
            </div>
          </div>
        </el-card>
        <el-table style="width: 100%;margin-top: 20px" :data="compProductParam.skuStockList" border>
          <el-table-column v-for="(item, index) in state.selectProductAttr" :label="item.name" :key="item.id"
            align="center">
            <template #default="scope">
              {{ getProductSkuSp(scope.row, index) }}
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.salesPrice')" width="100" align="center">
            <template #default="scope">
              <el-input v-model="scope.row.price"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.promotionPrice')" width="100" align="center">
            <template #default="scope">
              <el-input v-model="scope.row.promotionPrice"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.stock')" width="80" align="center">
            <template #default="scope">
              <el-input v-model="scope.row.stock"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.stockWarning')" width="80" align="center">
            <template #default="scope">
              <el-input v-model="scope.row.lowStock"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.skuCode')" width="160" align="center">
            <template #default="scope">
              <el-input v-model="scope.row.skuCode"></el-input>
            </template>
          </el-table-column>
          <el-table-column :label="t('pms.productAttr.actions')" width="80" align="center">
            <template #default="scope">
              <el-button type="primary" link @click="handleRemoveProductSku(scope.$index)">{{ t('common.delete') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
        <el-button type="primary" style="margin-top: 20px" @click="handleRefreshProductSkuList">{{ t('pms.productAttr.refreshList') }}
        </el-button>
        <el-button type="primary" style="margin-top: 20px" @click="handleSyncProductSkuPrice">{{ t('pms.productAttr.syncPrice') }}
        </el-button>
        <el-button type="primary" style="margin-top: 20px" @click="handleSyncProductSkuStock">{{ t('pms.productAttr.syncStock') }}
        </el-button>
      </el-form-item>
      <el-form-item :label="t('pms.productAttr.attributeImage')" v-if="hasAttrPic">
        <el-card shadow="never" class="cardBg">
          <div v-for="(item, index) in state.selectProductAttrPics" :key="'productAttrPic' + index">
            <span>{{ item.name }}:</span>
            <single-upload v-model="item.pic"
              style="width: 300px;display: inline-block;margin-left: 10px"></single-upload>
          </div>
        </el-card>
      </el-form-item>
      <el-form-item :label="t('pms.productAttr.productParameters')">
        <el-card shadow="never" class="cardBg">
          <div v-for="(item, index) in state.selectProductParam" :class="{ littleMarginTop: index !== 0 }"
            :key="'productParam' + index">
            <div class="paramInputLabel">{{ item.name }}:</div>
            <el-select v-if="item.inputType === 1" class="paramInput" v-model="state.selectProductParam[index]!.value">
              <el-option v-for="item2 in getParamInputList(item.inputList!)" :key="item2" :label="item2" :value="item2">
              </el-option>
            </el-select>
            <el-input v-else class="paramInput" v-model="state.selectProductParam[index]!.value"></el-input>
          </div>
        </el-card>
      </el-form-item>
      <el-form-item :label="t('pms.productAttr.productGallery')">
        <multi-upload v-model="selectProductPics"></multi-upload>
      </el-form-item>
      <el-form-item :label="t('pms.productAttr.productDetails')">
        <el-tabs v-model="state.activeHtmlName" type="card" style="width: 100%;">
          <el-tab-pane :label="t('pms.productAttr.desktopDetails')" name="pc">
            <tinymce :height="720" v-model="compProductParam.detailHtml!" />
          </el-tab-pane>
          <el-tab-pane :label="t('pms.productAttr.mobileDetails')" name="mobile">
            <tinymce :height="720" v-model="compProductParam.detailMobileHtml!" />
          </el-tab-pane>
        </el-tabs>
      </el-form-item>
      <el-form-item>
        <div style="width: 100%; text-align: center;">
          <el-button @click="handlePrev">{{ t('pms.productAttr.previousStep') }}</el-button>
          <el-button type="primary" @click="handleNext">{{ t('pms.productAttr.nextStep') }}</el-button>
        </div>
      </el-form-item>
    </el-form>
  </div>
</template>

<style scoped>
.littleMarginLeft {
  margin-left: 10px;
}

.littleMarginTop {
  margin-top: 10px;
}

.paramInput {
  width: 250px;
}

.paramInputLabel {
  display: inline-block;
  width: 100px;
  text-align: right;
  padding-right: 10px
}

.cardBg {
  background: #F8F9FC;
}
</style>
