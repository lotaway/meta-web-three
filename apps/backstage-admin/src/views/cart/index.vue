<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Delete, Refresh, ShoppingCart } from '@element-plus/icons-vue'
import {
  getCartListWithPromotionAPI,
  addCartItemAPI,
  updateCartQuantityAPI,
  deleteCartItemsAPI,
  clearCartAPI,
  type CartItem
} from '@/apis/cart'

const { t } = useI18n()

const list = ref<CartItem[]>([])
const listLoading = ref(true)
const total = ref(0)

const selectedRows = ref<CartItem[]>([])

const dialogVisible = ref(false)
const dialogLoading = ref(false)

const formData = ref({
  productId: 0,
  productSkuId: 0,
  quantity: 1
})

const promotionTypeOptions = computed(() => [
  { label: t('cartManagement.discountType'), value: 'discount' },
  { label: t('cartManagement.couponType'), value: 'coupon' },
  { label: t('cartManagement.flashSaleType'), value: 'flash' }
])

const totalAmount = computed(() => {
  return list.value.reduce((sum, item) => {
    const price = item.price || 0
    const discount = item.discountAmount || 0
    return sum + (price - discount) * item.quantity
  }, 0)
})

const totalItems = computed(() => {
  return list.value.reduce((sum, item) => sum + item.quantity, 0)
})

const handleQuery = async () => {
  listLoading.value = true
  try {
    const res = await getCartListWithPromotionAPI()
    list.value = res.data ?? []
    total.value = list.value.length
  } catch (error: unknown) {
    console.error('Failed to load cart items:', error)
    ElMessage.error(t('cartManagement.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSelectionChange = (rows: CartItem[]) => {
  selectedRows.value = rows
}

const handleAdd = () => {
  formData.value = {
    productId: 0,
    productSkuId: 0,
    quantity: 1
  }
  dialogVisible.value = true
}

const submitCartItem = async () => {
  dialogLoading.value = true
  try {
    await addCartItemAPI(formData.value)
    ElMessage.success(t('message.operationSuccess'))
    dialogVisible.value = false
    await handleQuery()
  } catch (error: unknown) {
    console.error('Failed to add cart item:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleSubmit = () => {
  if (!Number.isSafeInteger(formData.value.productId) || formData.value.productId <= 0) {
    ElMessage.warning(t('cartManagement.selectProduct'))
    return
  }
  if (!Number.isSafeInteger(formData.value.productSkuId) || formData.value.productSkuId <= 0) {
    ElMessage.warning(t('cartManagement.selectSku'))
    return
  }
  if (!Number.isSafeInteger(formData.value.quantity) || formData.value.quantity <= 0) {
    ElMessage.warning(t('cartManagement.quantityPositive'))
    return
  }
  submitCartItem()
}

const handleUpdateQuantity = async (row: CartItem, quantity?: number) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) return
  if (typeof quantity !== 'number' || !Number.isSafeInteger(quantity) || quantity <= 0) {
    ElMessage.warning(t('cartManagement.quantityPositive'))
    return
  }
  try {
    await updateCartQuantityAPI(row.id, quantity)
    ElMessage.success(t('message.operationSuccess'))
    await handleQuery()
  } catch (error: unknown) {
    console.error('Failed to update cart quantity:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const deleteCartItems = async (ids: number[]) => {
  try {
    await deleteCartItemsAPI(ids)
    ElMessage.success(t('message.operationSuccess'))
    await handleQuery()
  } catch (error: unknown) {
    console.error('Failed to delete cart items:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleDelete = async (row?: CartItem) => {
  const ids = (row ? [row.id] : selectedRows.value.map(item => item.id))
    .filter((id): id is number => typeof id === 'number' && Number.isSafeInteger(id) && id > 0)
  if (ids.length === 0) {
    ElMessage.warning(t('cartManagement.selectItemsToDelete'))
    return
  }
  try {
    await ElMessageBox.confirm(t('cartManagement.deleteConfirm', { count: ids.length }), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCartItems(ids)
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm cart deletion:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleClear = async () => {
  try {
    await ElMessageBox.confirm(t('cartManagement.clearConfirm'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await clearCartAPI()
    ElMessage.success(t('message.operationSuccess'))
    await handleQuery()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to clear cart:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleRefresh = () => {
  handleQuery()
}

const formatPrice = (price?: number) => {
  if (!price) return '¥0.00'
  return `¥${price.toFixed(2)}`
}

const formatDate = (date?: string) => {
  if (!date) return '-'
  return new Date(date).toLocaleString()
}

const getPromotionTypeLabel = (type?: string) => {
  const option = promotionTypeOptions.value.find(o => o.value === type)
  return option ? option.label : '-'
}

onMounted(() => {
  handleQuery()
})
</script>

<template>
  <div class="cart-container">

    <div class="header">
      <h2>
        <ShoppingCart class="icon" />
        {{ t('cartManagement.title') }}
      </h2>
      <div class="header-actions">
        <el-button type="primary" :icon="Plus" @click="handleAdd">
          {{ t('cartManagement.addItem') }}
        </el-button>
        <el-button type="danger" :icon="Delete" :disabled="selectedRows.length === 0" @click="handleDelete()">
          {{ t('cartManagement.deleteSelected') }}
        </el-button>
        <el-button type="warning" :icon="Refresh" @click="handleClear">
          {{ t('cartManagement.clearCart') }}
        </el-button>
        <el-button :icon="Refresh" @click="handleRefresh">
          {{ t('cartManagement.refresh') }}
        </el-button>
      </div>
    </div>

    <div class="statistics">
      <el-card class="stat-card">
        <div class="stat-label">{{ t('cartManagement.totalItems') }}</div>
        <div class="stat-value">{{ totalItems }}</div>
      </el-card>
      <el-card class="stat-card">
        <div class="stat-label">{{ t('cartManagement.totalAmount') }}</div>
        <div class="stat-value">{{ formatPrice(totalAmount) }}</div>
      </el-card>
      <el-card class="stat-card">
        <div class="stat-label">{{ t('cartManagement.cartItems') }}</div>
        <div class="stat-value">{{ total }}</div>
      </el-card>
    </div>

    <el-table
      v-loading="listLoading"
      :data="list"
      border
      stripe
      @selection-change="handleSelectionChange"
      class="cart-table"
    >
      <el-table-column type="selection" width="55" />
      <el-table-column  :label="t('cartManagement.id')" prop="id" width="80" />
      <el-table-column  :label="t('cartManagement.product')" min-width="200">
        <template #default="{ row }">
          <div class="product-info">
            <img v-if="row.productPic" :src="row.productPic" class="product-pic" :alt="row.productName || t('imageAlt.productImage')" />
            <div class="product-detail">
              <div class="product-name">{{ row.productName }}</div>
              <div class="product-subtitle">{{ row.productSubTitle }}</div>
            </div>
          </div>
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.skuCode')" prop="productSkuCode" width="120" />
      <el-table-column  :label="t('cartManagement.price')" width="100">
        <template #default="{ row }">
          {{ formatPrice(row.price) }}
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.quantity')" width="120">
        <template #default="{ row }">
          <el-input-number
            v-model="row.quantity"
            :min="1"
            :max="999"
            size="small"
            @change="(val?: number) => handleUpdateQuantity(row as CartItem, val || 1)"
          />
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.discount')" width="100">
        <template #default="{ row }">
          <span class="discount">{{ formatPrice(row.discountAmount) }}</span>
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.subtotal')" width="120">
        <template #default="{ row }">
          <strong>{{ formatPrice((row.price - (row.discountAmount || 0)) * row.quantity) }}</strong>
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.promotion')" width="150">
        <template #default="{ row }">
          <el-tag v-if="row.promotionTag" type="warning" size="small">
            {{ row.promotionTag }}
          </el-tag>
          <span v-else>-</span>
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.promotionType')" width="120">
        <template #default="{ row }">
          {{ getPromotionTypeLabel(row.promotionType) }}
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.member')" width="120">
        <template #default="{ row }">
          {{ row.memberNickname || row.memberId }}
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.createTime')" width="160">
        <template #default="{ row }">
          {{ formatDate(row.createDate) }}
        </template>
      </el-table-column>
      <el-table-column  :label="t('cartManagement.actions')" width="120" fixed="right">
        <template #default="{ row }">
          <el-button type="danger" size="small" :icon="Delete" @click="handleDelete(row as CartItem)">
            {{ t('cartManagement.delete') }}
          </el-button>
        </template>
      </el-table-column>
    </el-table>

    <el-dialog
      v-model="dialogVisible"
       :title="t('cartManagement.addDialogTitle')"
      width="min(500px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form :model="formData" label-width="120px">
        <el-form-item  :label="t('cartManagement.productId')" required>
          <el-input v-model.number="formData.productId" type="number"  :placeholder="t('cartManagement.enterProductId')" />
        </el-form-item>
        <el-form-item  :label="t('cartManagement.skuId')" required>
          <el-input v-model.number="formData.productSkuId" type="number"  :placeholder="t('cartManagement.enterSkuId')" />
        </el-form-item>
        <el-form-item  :label="t('cartManagement.quantity')" required>
          <el-input-number v-model="formData.quantity" :min="1" :max="999" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('cartManagement.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.cart-container {
  padding: 20px;
}

.header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  margin-bottom: 20px;
}

.header h2 {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 0;
}

.header .icon {
  font-size: 24px;
}

.header-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.statistics {
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  margin-bottom: 20px;
}

.stat-card {
  flex: 1 1 180px;
  min-width: 0;
  text-align: center;
}

.stat-label {
  font-size: 14px;
  color: #666;
  margin-bottom: 10px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #409eff;
}

.cart-table {
  width: 100%;
}

.product-info {
  display: flex;
  align-items: center;
  gap: 10px;
}

.product-pic {
  width: 50px;
  height: 50px;
  object-fit: cover;
  border-radius: 4px;
  border: 1px solid #eee;
}

.product-detail {
  flex: 1;
  min-width: 0;
}

.product-name {
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.product-subtitle {
  font-size: 12px;
  color: #999;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.discount {
  color: #f56c6c;
}

@media (max-width: 768px) {
  .cart-container {
    padding: 12px;
  }

  .header {
    align-items: flex-start;
  }

  .header-actions {
    width: 100%;
  }

  .statistics {
    gap: 12px;
  }

  .stat-card {
    flex-basis: calc(50% - 6px);
  }
}

@media (max-width: 480px) {
  .stat-card {
    flex-basis: 100%;
  }
}
</style>
