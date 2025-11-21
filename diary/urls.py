# diary/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('new/', views.new_entry, name='new_entry'),
    path('entry/<int:pk>/', views.entry_detail, name='entry_detail'),
    path('trend/', views.trend_plot, name='trend_plot'),
]
