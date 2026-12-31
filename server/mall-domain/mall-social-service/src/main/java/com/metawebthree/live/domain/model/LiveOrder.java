package com.metawebthree.live.domain.model;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;

@TableName("tb_live_order")
public class LiveOrder {
    @TableId(type = IdType.INPUT)
    private Long id;
    private Long roomId;
    private Long productId;
    private Long liveProductId;
    private Long userId;
    private Long orderId;
    private Long shippingAddressId;
    private String requestId;
    private Integer quantity;
    private Long totalAmount;
    private Integer status;
    private Integer compensationAttempts;
    private String compensationLastError;
    private String createTime;
    private String updateTime;

    public LiveOrder() {
    }

    public Long getId() {
        return id;
    }

    public void setId(Long id) {
        this.id = id;
    }

    public Long getRoomId() {
        return roomId;
    }

    public void setRoomId(Long roomId) {
        this.roomId = roomId;
    }

    public Long getProductId() {
        return productId;
    }

    public void setProductId(Long productId) {
        this.productId = productId;
    }

    public Long getLiveProductId() {
        return liveProductId;
    }

    public void setLiveProductId(Long liveProductId) {
        this.liveProductId = liveProductId;
    }

    public Long getUserId() {
        return userId;
    }

    public void setUserId(Long userId) {
        this.userId = userId;
    }

    public Long getOrderId() {
        return orderId;
    }

    public void setOrderId(Long orderId) {
        this.orderId = orderId;
    }

    public Long getShippingAddressId() {
        return shippingAddressId;
    }

    public void setShippingAddressId(Long shippingAddressId) {
        this.shippingAddressId = shippingAddressId;
    }

    public String getRequestId() {
        return requestId;
    }

    public void setRequestId(String requestId) {
        this.requestId = requestId;
    }

    public Integer getQuantity() {
        return quantity;
    }

    public void setQuantity(Integer quantity) {
        this.quantity = quantity;
    }

    public Long getTotalAmount() {
        return totalAmount;
    }

    public void setTotalAmount(Long totalAmount) {
        this.totalAmount = totalAmount;
    }

    public Integer getStatus() {
        return status;
    }

    public void setStatus(Integer status) {
        this.status = status;
    }

    public Integer getCompensationAttempts() {
        return compensationAttempts;
    }

    public void setCompensationAttempts(Integer compensationAttempts) {
        this.compensationAttempts = compensationAttempts;
    }

    public String getCompensationLastError() {
        return compensationLastError;
    }

    public void setCompensationLastError(String compensationLastError) {
        this.compensationLastError = compensationLastError;
    }

    public String getCreateTime() {
        return createTime;
    }

    public void setCreateTime(String createTime) {
        this.createTime = createTime;
    }

    public String getUpdateTime() {
        return updateTime;
    }

    public void setUpdateTime(String updateTime) {
        this.updateTime = updateTime;
    }
}