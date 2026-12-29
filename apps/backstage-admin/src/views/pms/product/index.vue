<script setup lang="ts">
import { Search, Tickets, Edit } from '@element-plus/icons-vue'
import type { PmsProduct } from '@/types/product'
import { PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'
import { useProductManagement } from './useProductManagement'

const {
  listQuery,
  list,
  total,
  listLoading,
  brandOptions,
  productCateOptions,
  selectProductCateValue,
  publishStatusOptions,
  verifyStatusOptions,
  operates,
  operateType,
  multipleSelection,
  editSkuInfo,
  getProductSkuSp,
  handleShowSkuEditDialog,
  handleSearchEditSku,
  handleEditSkuConfirm,
  handleSearchList,
  handleAddProduct,
  handleBatchOperate,
  handleSizeChange,
  handleCurrentChange,
  handleSelectionChange,
  handlePublishStatusChange,
  handleNewStatusChange,
  handleRecommendStatusChange,
  handleResetSearch,
  handleDelete,
  handleUpdateProduct,
  verifyStatusFilter
} = useProductManagement()
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('product.filterSearch') }}</span>
        <el-button style="float: right" @click="handleSearchList()" type="primary">
          {{ t('product.queryResult') }}
        </el-button>
        <el-button style="float: right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('product.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 20px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('product.productName') + '：'">
            <el-input style="width: 203px" v-model="listQuery.keyword" :placeholder="t('product.productName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('product.productSn') + '：'">
            <el-input style="width: 203px" v-model="listQuery.productSn" :placeholder="t('product.productSn')"></el-input>
          </el-form-item>
          <el-form-item :label="t('product.productCategory') + '：'">
            <el-cascader clearable v-model="selectProductCateValue" :options="productCateOptions">
            </el-cascader>
          </el-form-item>
          <el-form-item :label="t('product.brand') + '：'">
            <el-select v-model="listQuery.brandId" :placeholder="t('product.selectBrand')" clearable style="width: 203px;">
              <el-option v-for="item in brandOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('product.onSale') + '：'">
            <el-select v-model="listQuery.publishStatus" :placeholder="t('product.all')" clearable style="width: 203px;">
              <el-option v-for="item in publishStatusOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('product.verifyStatus') + '：'">
            <el-select v-model="listQuery.verifyStatus" :placeholder="t('product.all')" clearable style="width: 203px;">
              <el-option v-for="item in verifyStatusOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('product.dataList') }}</span>
      <el-button class="btn-add" @click="handleAddProduct()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productTable" :data="list" style="width: 100%" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productImage')" width="120" align="center">
          <template #default="scope"><img style="height: 80px" :src="scope.row.pic" :alt="scope.row.name"></template>
        </el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">
            <p>{{ scope.row.name }}</p>
            <p>{{ t('product.brand') }}：{{ scope.row.brandName }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.priceSn')" width="120" align="center">
          <template #default="scope">
            <p>{{ t('product.price') }}：￥{{ scope.row.price }}</p>
            <p>{{ t('product.sn') }}：{{ scope.row.productSn }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.tag')" width="140" align="center">
          <template #default="scope">
            <p style="margin: 6px 0px;">{{ t('product.onSale') }}：
              <el-switch @change="handlePublishStatusChange(scope.row as PmsProduct)" :active-value="1"
                :inactive-value="0" v-model="scope.row.publishStatus">
              </el-switch>
            </p>
            <p style="margin: 6px 0px;">{{ t('product.new') }}：
              <el-switch @change="handleNewStatusChange(scope.row as PmsProduct)" :active-value="1" :inactive-value="0"
                v-model="scope.row.newStatus">
              </el-switch>
            </p>
            <p style="margin: 6px 0px;">{{ t('product.recommended') }}：
              <el-switch @change="handleRecommendStatusChange(scope.row as PmsProduct)" :active-value="1"
                :inactive-value="0" v-model="scope.row.recommandStatus">
              </el-switch>
            </p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('product.skuStock')" width="100" align="center">
          <template #default="scope">
            <el-button type="primary" :icon="Edit" size="large" :aria-label="t('common.edit')" :title="t('common.edit')"
              @click="handleShowSkuEditDialog(scope.row as PmsProduct)" circle></el-button>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.sales')" width="100" align="center">
          <template #default="scope">{{ scope.row.sale }}</template>
        </el-table-column>
        <el-table-column :label="t('product.verifyStatus')" width="100" align="center">
          <template #default="scope">
            <p>{{ verifyStatusFilter(scope.row.verifyStatus) }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.operation')" width="160" align="center">
          <template #default="scope">
            <p>
              <el-button size="small" @click="handleUpdateProduct(scope.row as PmsProduct)">
                {{ t('common.edit') }}
              </el-button>
            </p>
            <p>
              <el-button size="small" type="danger" @click="handleDelete(scope.row as PmsProduct)">
                {{ t('common.delete') }}
              </el-button>
            </p>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('product.batchOperate')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="PAGE_SIZE_OPTIONS"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" :title="t('dialog.editProductInfo')" v-model="editSkuInfo.dialogVisible" width="min(640px, calc(100vw - 32px))">
      <span>{{ t('dialog.productSn') }}：</span>
      <span>{{ editSkuInfo.productSn }}</span>
      <el-input :placeholder="t('dialog.searchBySkuCode')" v-model="editSkuInfo.keyword" style="width: 60%;margin-left: 20px">
        <template #append>
          <el-button :icon="Search" @click="handleSearchEditSku"></el-button>
        </template>
      </el-input>
      <el-table style="width: 100%;margin-top: 20px" :data="editSkuInfo.stockList" border>
        <el-table-column :label="t('dialog.skuCode')" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.skuCode"></el-input>
          </template>
        </el-table-column>
        <el-table-column v-for="(item, index) in editSkuInfo.productAttr" :label="item.name" :key="item.id"
          align="center">
          <template #default="scope">
            {{ getProductSkuSp(scope.row, index) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.salePrice')" width="80" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.price"></el-input>
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.productStock')" width="80" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.stock"></el-input>
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.lowStockWarning')" width="100" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.lowStock"></el-input>
          </template>
        </el-table-column>
      </el-table>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="editSkuInfo.dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleEditSkuConfirm">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
