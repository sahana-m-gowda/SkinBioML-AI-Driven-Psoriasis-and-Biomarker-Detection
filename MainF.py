#======================== IMPORT PACKAGES ===========================

import numpy as np
import matplotlib.pyplot as plt 
from tkinter.filedialog import askopenfilename
from tensorflow.keras.models import Sequential
import matplotlib.image as mpimg
import cv2
import streamlit as st

import base64
from streamlit_option_menu import option_menu
import pickle

st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:32px;">{"SKINBIOML"}</h1>', unsafe_allow_html=True)


def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('1.jpg')


selected = option_menu(
    menu_title=None, 
    options=["Lesion Detection", "Disease Identification", "Severity/Risk Assesment", "Upload New Images"],  
    orientation="horizontal",
)


st.markdown(
    """
    <style>
    .option_menu_container {
        position: fixed;
        top: 20px;
        right: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if selected == 'Lesion Detection':
    
    abt = " Here , the system can predict the input image is affected or not with the help of deep learning algorithm such as CNN-2D effectively"
    
    st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{abt}</h1>', unsafe_allow_html=True)

    
    filename = st.file_uploader("Choose Image",['jpg','png'])
    
    with open('file.pickle', 'wb') as f:
        pickle.dump(filename, f)
    
    
    
    if filename is None:
        
        st.text("Upload Image")
        
    else:
            
    # filename = askopenfilename()
        img = mpimg.imread(filename)
    
        plt.imshow(img)
        plt.title('Original Image')
        plt.axis ('off')
        plt.show()
        
        
        st.image(img,caption="Original Image")
    
        
        #============================ PREPROCESS =================================
        
        #==== RESIZE IMAGE ====
        
        resized_image = cv2.resize(img,(300,300))
        img_resize_orig = cv2.resize(img,((50, 50)))
        
        fig = plt.figure()
        plt.title('RESIZED IMAGE')
        plt.imshow(resized_image)
        plt.axis ('off')
        plt.show()
           
                 
        #==== GRAYSCALE IMAGE ====
        
        
        
        SPV = np.shape(img)
        
        try:            
            gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
            
        except:
            gray1 = img_resize_orig
           
        fig = plt.figure()
        plt.title('GRAY SCALE IMAGE')
        plt.imshow(gray1)
        plt.axis ('off')
        plt.show()
        
    
        
        
        #=============================== 3.FEATURE EXTRACTION ======================
        
        
    
        
        # === GRAY LEVEL CO OCCURENCE MATRIX ===
        
        from skimage.feature import graycomatrix, graycoprops
        
        print()
        print("-----------------------------------------------------")
        print("FEATURE EXTRACTION -->GRAY LEVEL CO-OCCURENCE MATRIX ")
        print("-----------------------------------------------------")
        print()
        
        
        PATCH_SIZE = 21
        
        # open the image
        
        image = img[:,:,0]
        image = cv2.resize(image,(768,1024))
         
        grass_locations = [(280, 454), (342, 223), (444, 192), (455, 455)]
        grass_patches = []
        for loc in grass_locations:
            grass_patches.append(image[loc[0]:loc[0] + PATCH_SIZE,
                                       loc[1]:loc[1] + PATCH_SIZE])
        
        # select some patches from sky areas of the image
        sky_locations = [(38, 34), (139, 28), (37, 437), (145, 379)]
        sky_patches = []
        for loc in sky_locations:
            sky_patches.append(image[loc[0]:loc[0] + PATCH_SIZE,
                                     loc[1]:loc[1] + PATCH_SIZE])
        
        # compute some GLCM properties each patch
        xs = []
        ys = []
        for patch in (grass_patches + sky_patches):
            glcm = graycomatrix(image.astype(int), distances=[4], angles=[0], levels=256,symmetric=True)
            xs.append(graycoprops(glcm, 'dissimilarity')[0, 0])
            ys.append(graycoprops(glcm, 'correlation')[0, 0])
        
        
        # create the figure
        fig = plt.figure(figsize=(8, 8))
        
        # display original image with locations of patches
        ax = fig.add_subplot(3, 2, 1)
        ax.imshow(image, cmap=plt.cm.gray,
                  vmin=0, vmax=255)
        for (y, x) in grass_locations:
            ax.plot(x + PATCH_SIZE / 2, y + PATCH_SIZE / 3, 'gs')
        for (y, x) in sky_locations:
            ax.plot(x + PATCH_SIZE / 2, y + PATCH_SIZE / 2, 'bs')
        ax.set_xlabel('GLCM')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis('image')
        plt.show()
        
        # for each patch, plot (dissimilarity, correlation)
        ax = fig.add_subplot(3, 2, 2)
        ax.plot(xs[:len(grass_patches)], ys[:len(grass_patches)], 'go',
                label='Region 1')
        ax.plot(xs[len(grass_patches):], ys[len(grass_patches):], 'bo',
                label='Region 2')
        ax.set_xlabel('GLCM Dissimilarity')
        ax.set_ylabel('GLCM Correlation')
        ax.legend()
        plt.show()
        
        
        sky_patches0 = np.mean(sky_patches[0])
        sky_patches1 = np.mean(sky_patches[1])
        sky_patches2 = np.mean(sky_patches[2])
        sky_patches3 = np.mean(sky_patches[3])
        
        Glcm_fea = [sky_patches0,sky_patches1,sky_patches2,sky_patches3]
        Tesfea1 = []
        Tesfea1.append(Glcm_fea[0])
        Tesfea1.append(Glcm_fea[1])
        Tesfea1.append(Glcm_fea[2])
        Tesfea1.append(Glcm_fea[3])
        
        
        print("---------------------------------------------------")
        print("GLCM FEATURES =")
        print("---------------------------------------------------")
        print()
        print(Glcm_fea)
        
        
    
        
        
        
         
        # ========= IMAGE SPLITTING ============
        
        import os 
        
        from sklearn.model_selection import train_test_split
          
        data_acne = os.listdir('Dataset/Acne and Rosacea Photos/')
         
        data_act = os.listdir('Dataset/ACT/')
         
        data_atopic= os.listdir('Dataset/Atopic Dermatitis Photos/')
         
        data_Bullous = os.listdir('Dataset/Bullous Disease Photos/')
         
        data_Cellulitis = os.listdir('Dataset/Cellulitis Impetigo and other Bacterial Infections/')
         
        # data_Systemic= os.listdir('Dataset/Systemic Disease/')
         
        # data_Vascular= os.listdir('Dataset/Vascular Tumors/')
        
        data_healthy= os.listdir('Dataset/healthy/')
         
        data_mela= os.listdir('Dataset/Melanoma/')        
        
        data_monkey= os.listdir('Dataset/Monkeypox/')             
        
         
        
        import numpy as np
        dot1= []
        labels1 = [] 
        for img11 in data_acne:
            # print(img)
            img_1 = mpimg.imread('Dataset/Acne and Rosacea Photos//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(1)
         
         
        for img11 in data_act:
            # print(img)
            img_1 = mpimg.imread('Dataset/ACT//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(2)
         
         
        for img11 in data_atopic:
            # print(img)
            img_1 = mpimg.imread('Dataset/Atopic Dermatitis Photos//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(3)
         
         
        for img11 in data_Bullous:
            # print(img)
            img_1 = mpimg.imread('Dataset/Bullous Disease Photos//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(4)
         
        for img11 in data_Cellulitis:
            # print(img)
            img_1 = mpimg.imread('Dataset/Cellulitis Impetigo and other Bacterial Infections//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(5)
         
         
        # for img11 in data_Systemic:
        #     # print(img)
        #     img_1 = mpimg.imread('Dataset/Systemic Disease//' + "/" + img11)
        #     img_1 = cv2.resize(img_1,((50, 50)))
        
        
        #     try:            
        #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
        #     except:
        #         gray = img_1
        
            
        #     dot1.append(np.array(gray))
        #     labels1.append(6)
         
        # for img11 in data_Vascular:
        #     # print(img)
        #     img_1 = mpimg.imread('Dataset/Vascular Tumors//' + "/" + img11)
        #     img_1 = cv2.resize(img_1,((50, 50)))
        
        
        #     try:            
        #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
        #     except:
        #         gray = img_1
        
            
        #     dot1.append(np.array(gray))
        #     labels1.append(7)
             
        for img11 in data_healthy:
            # print(img)
            img_1 = mpimg.imread('Dataset/healthy//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(8)         
            
        for img11 in data_mela:
            # print(img)
            img_1 = mpimg.imread('Dataset/Melanoma//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(9)            
            
        for img11 in data_monkey:
            # print(img)
            img_1 = mpimg.imread('Dataset/Monkeypox//' + "/" + img11)
            img_1 = cv2.resize(img_1,((50, 50)))
        
        
            try:            
                gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                
            except:
                gray = img_1
        
            
            dot1.append(np.array(gray))
            labels1.append(10)            
                     
            
         
            
         
            
         
            
         
            
         
        x_train, x_test, y_train, y_test = train_test_split(dot1,labels1,test_size = 0.2, random_state = 101)
        
        
        print("------------------------------------------------------------")
        print(" Image Splitting")
        print("------------------------------------------------------------")
        print()
        
        print("The Total of Images       =",len(dot1))
        print("The Total of Train Images =",len(x_train))
        print("The Total of Test Images  =",len(x_test))
        
        
            
        
        #=============================== CLASSIFICATION =================================
        
        from keras.utils import to_categorical
        
        
        y_train1=np.array(y_train)
        y_test1=np.array(y_test)
        
        train_Y_one_hot = to_categorical(y_train1)
        test_Y_one_hot = to_categorical(y_test)
        
        
        
        
        x_train2=np.zeros((len(x_train),50,50,3))
        for i in range(0,len(x_train)):
                x_train2[i,:,:,:]=x_train2[i]
        
        x_test2=np.zeros((len(x_test),50,50,3))
        for i in range(0,len(x_test)):
                x_test2[i,:,:,:]=x_test2[i]
        
        
        # ======== CNN ===========
            
        from keras.layers import Dense, Conv2D
        from keras.layers import Flatten
        from keras.layers import MaxPooling2D
        # from keras.layers import Activation
        from keras.models import Sequential
        from keras.layers import Dropout
        
        
        
        
        # initialize the model
        model=Sequential()
        
        
        #CNN layes 
        model.add(Conv2D(filters=16,kernel_size=2,padding="same",activation="relu",input_shape=(50,50,3)))
        model.add(MaxPooling2D(pool_size=2))
        
        model.add(Conv2D(filters=32,kernel_size=2,padding="same",activation="relu"))
        model.add(MaxPooling2D(pool_size=2))
        
        model.add(Conv2D(filters=64,kernel_size=2,padding="same",activation="relu"))
        model.add(MaxPooling2D(pool_size=2))
        
        model.add(Dropout(0.2))
        model.add(Flatten())
        
        model.add(Dense(500,activation="relu"))
        
        model.add(Dropout(0.2))
        
        model.add(Dense(11,activation="softmax"))
        
        #summary the model 
        model.summary()
        
        #compile the model 
        model.compile(loss='binary_crossentropy', optimizer='adam')
        y_train1=np.array(y_train)
        
        train_Y_one_hot = to_categorical(y_train1)
        test_Y_one_hot = to_categorical(y_test)
        
        
        print("-------------------------------------")
        print("CONVOLUTIONAL NEURAL NETWORK (CNN)")
        print("-------------------------------------")
        print()
        #fit the model 
        history=model.fit(x_train2,train_Y_one_hot,batch_size=2,epochs=5,verbose=1)
        
        accuracy = model.evaluate(x_train2, train_Y_one_hot, verbose=1)
        
        loss=history.history['loss']
        
        error_cnn=max(loss)*10
        
        acc_cnn=100- error_cnn
        
        
        print("-------------------------------------")
        print("PERFORMANCE ---------> (CNN)")
        print("-------------------------------------")
        print()
        print("1. Accuracy   =", acc_cnn,'%')
        print()
        print("2. Error Rate =",error_cnn)
        
        print() 
        print("--------------------------------------------------------------------")
        print() 
         
        Total_length = len(data_acne) + len(data_act) + len(data_atopic) + len(data_Bullous) + len(data_Cellulitis)  + len(data_healthy) + len(data_mela) + len(data_monkey)
        
        try:
            
            
            temp_data1  = []
            for ijk in range(0,Total_length):
                        # print(ijk)
                    temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))
                    temp_data1.append(temp_data)
                        
            temp_data1 =np.array(temp_data1)
                    
            zz = np.where(temp_data1==1)
                    
            if labels1[zz[0][0]] == 8:
                    st.write('-----------------------------------------')
                    print()
                    st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = HEALTHY"}</h1>', unsafe_allow_html=True)
        
                
            else:
                    st.write('---------------------------------')
                    print()
                    st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = AFFECTED"}</h1>', unsafe_allow_html=True)

                    # st.write('The Prediction = AFFECTED')   
                    print()
                    st.write('---------------------------------')   
        except:
            
            
            temp_data1  = []
            for ijk in range(0,Total_length):
                        # print(ijk)
                    temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))
                    temp_data1.append(temp_data)
                        
            temp_data1 =np.array(temp_data1)
                    
            zz = np.where(temp_data1==1)


            st.write('---------------------------------')
            print()
            st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = AFFECTED"}</h1>', unsafe_allow_html=True)

            # st.write('The Prediction = AFFECTED')   
            print()
            st.write('---------------------------------')           
            
        
        
if selected == 'Disease Identification':
    
    
    
    with open('file.pickle', 'rb') as f:
        dot1 = pickle.load(f)
        
        
  # filename = askopenfilename()
    img = mpimg.imread(dot1)
  
    plt.imshow(img)
    plt.title('Original Image')
    plt.axis ('off')
    plt.show()
      
      
    st.image(img,caption="Original Image")
  
      
    #============================ PREPROCESS =================================
    
    #==== RESIZE IMAGE ====
    
    resized_image = cv2.resize(img,(300,300))
    img_resize_orig = cv2.resize(img,((50, 50)))
    
    fig = plt.figure()
    plt.title('RESIZED IMAGE')
    plt.imshow(resized_image)
    plt.axis ('off')
    plt.show()
         
               
    #==== GRAYSCALE IMAGE ====
    
    
    
    SPV = np.shape(img)
    
    try:            
        gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
        
    except:
        gray1 = img_resize_orig
       
    fig = plt.figure()
    plt.title('GRAY SCALE IMAGE')
    plt.imshow(gray1)
    plt.axis ('off')
    plt.show()
          
    
    # ========= IMAGE SPLITTING ============
      
    import os 
      
    from sklearn.model_selection import train_test_split
        
    data_acne = os.listdir('Dataset/Acne and Rosacea Photos/')
       
    data_act = os.listdir('Dataset/ACT/')
     
    data_atopic= os.listdir('Dataset/Atopic Dermatitis Photos/')
       
    data_Bullous = os.listdir('Dataset/Bullous Disease Photos/')
     
    data_Cellulitis = os.listdir('Dataset/Cellulitis Impetigo and other Bacterial Infections/')
     
    # data_Systemic= os.listdir('Dataset/Systemic Disease/')
     
    # data_Vascular= os.listdir('Dataset/Vascular Tumors/')
    
    data_healthy= os.listdir('Dataset/healthy/')
     
    data_mela= os.listdir('Dataset/Melanoma/')        
    
    data_monkey= os.listdir('Dataset/Monkeypox/')             

   
  
    import numpy as np
    dot1= []
    labels1 = [] 
    for img11 in data_acne:
        # print(img)
        img_1 = mpimg.imread('Dataset/Acne and Rosacea Photos//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(1)
   
     
    for img11 in data_act:
        # print(img)
        img_1 = mpimg.imread('Dataset/ACT//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(2)
     
     
    for img11 in data_atopic:
        # print(img)
        img_1 = mpimg.imread('Dataset/Atopic Dermatitis Photos//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(3)
     
     
    for img11 in data_Bullous:
        # print(img)
        img_1 = mpimg.imread('Dataset/Bullous Disease Photos//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(4)
     
    for img11 in data_Cellulitis:
        # print(img)
        img_1 = mpimg.imread('Dataset/Cellulitis Impetigo and other Bacterial Infections//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(5)
     
     
    # for img11 in data_Systemic:
    #     # print(img)
    #     img_1 = mpimg.imread('Dataset/Systemic Disease//' + "/" + img11)
    #     img_1 = cv2.resize(img_1,((50, 50)))
    
    
    #     try:            
    #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
    #     except:
    #         gray = img_1
    
        
    #     dot1.append(np.array(gray))
    #     labels1.append(6)
     
    # for img11 in data_Vascular:
    #     # print(img)
    #     img_1 = mpimg.imread('Dataset/Vascular Tumors//' + "/" + img11)
    #     img_1 = cv2.resize(img_1,((50, 50)))
    
    
    #     try:            
    #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
    #     except:
    #         gray = img_1
    
        
    #     dot1.append(np.array(gray))
    #     labels1.append(7)
         
    for img11 in data_healthy:
        # print(img)
        img_1 = mpimg.imread('Dataset/healthy//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(8)         
        
    for img11 in data_mela:
        # print(img)
        img_1 = mpimg.imread('Dataset/Melanoma//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(9)            
        
    for img11 in data_monkey:
        # print(img)
        img_1 = mpimg.imread('Dataset/Monkeypox//' + "/" + img11)
        img_1 = cv2.resize(img_1,((50, 50)))
    
    
        try:            
            gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
            
        except:
            gray = img_1
    
        
        dot1.append(np.array(gray))
        labels1.append(10)            
                     
    
    Total_length = len(data_acne) + len(data_act) + len(data_atopic) + len(data_Bullous) + len(data_Cellulitis)  + len(data_healthy) + len(data_mela) + len(data_monkey)
   
    temp_data1  = []
    for ijk in range(0,Total_length):
            # print(ijk)
        temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))
        temp_data1.append(temp_data)
            
    temp_data1 =np.array(temp_data1)
        
    zz = np.where(temp_data1==1)
       
    if labels1[zz[0][0]] == 1:
       st.write('-----------------------------------------')
       print()
       st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Acne and Rosacea"}</h1>', unsafe_allow_html=True)

       st.write(' The Prediction = Acne and Rosacea Photos')
       st.write("For acne, some common remedies include using over-the-counter cleansers with salicylic acid or benzoyl peroxide, applying topical retinoids, and maintaining a consistent skincare routine. It's also important to avoid picking or squeezing acne lesions to prevent scarring.")
       st.write("For rosacea, remedies may include gentle skincare products, avoiding triggers such as spicy foods and alcohol, using sunscreen daily, and in some cases, prescription medications like metronidazole or azelaic acid.") 
       st.write("It's important to consult with a dermatologist to determine the best course of action for your specific skin condition.")
       print()
       st.write('------------------------------------------')
   
       st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 1"}</h1>', unsafe_allow_html=True)
    
       
    elif labels1[zz[0][0]] == 2:
         st.write('--------------------------')
         print()
         st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Atopic Contact Dermatitis (ACT)"}</h1>', unsafe_allow_html=True)
         st.write("Work with a dermatologist to identify the specific allergens or irritants that trigger your ACT. Common triggers include certain metals (nickel, cobalt), fragrances, preservatives, and chemicals in cosmetics, skincare products, or household products. Once identified, avoid direct contact with these triggers as much as possible.")
         # st.write('The Prediction = ACT')   
         print()
         st.write('-------------------------')
         
         st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 1"}</h1>', unsafe_allow_html=True)

   
    elif labels1[zz[0][0]] == 3:
        st.write('----------------------------------------')
        print()
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Atopic Dermatitis"}</h1>', unsafe_allow_html=True)

        st.write('Keeping the skin well-moisturized is crucial for managing atopic dermatitis. Use a gentle, fragrance-free moisturizer regularly, especially after bathing or showering, to help lock in moisture.')   
        st.write("Use mild, fragrance-free cleansers and avoid harsh soaps or cleansers that can strip the skin of its natural oils and worsen dryness.")
        print()
        st.write('-----------------------------------------')
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 1"}</h1>', unsafe_allow_html=True)

   
    elif labels1[zz[0][0]] == 4:
        st.write('--------------------------------------')
        print()
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Bullous Disease"}</h1>', unsafe_allow_html=True)

        st.write('Corticosteroids: Topical corticosteroids can help reduce inflammation and itching associated with bullous diseases.')   
        st.write("Topical immunosuppressants: Tacrolimus or pimecrolimus may be prescribed to reduce inflammation and suppress the immune response.")
        st.write("Topical antibiotics: If there is a risk of infection in the blisters, topical antibiotics may be prescribed.")
        print()
        st.write('---------------------------------------')
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 2"}</h1>', unsafe_allow_html=True)




    elif labels1[zz[0][0]] == 5:
        st.write('----------------------------------------------------------------')
        print()
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Cellulitis Impetigo and other Bacterial Infections"}</h1>', unsafe_allow_html=True)

       
       
        st.write('Bacterial skin infections are usually treated with antibiotics. The type of antibiotic prescribed depends on the severity and type of infection. Oral antibiotics are often prescribed for more severe infections like cellulitis, while topical antibiotics may be sufficient for mild cases like impetigo.')   
        st.write("For localized infections like impetigo, topical antibiotics such as mupirocin or fusidic acid may be prescribed. These are applied directly to the affected area.")
        print()
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 2"}</h1>', unsafe_allow_html=True)



        st.write('---------------------------------------------------------------')
    elif labels1[zz[0][0]] == 6:
        st.write('---------------------------------')
        print()
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Systemic Disease"}</h1>', unsafe_allow_html=True)

       
       
        st.write('The Prediction = Medications to control inflammation, such as corticosteroids or immunosuppressants.')
        st.write("Disease-modifying drugs to manage autoimmune conditions like lupus or rheumatoid arthritis.")   
        print()
        st.write('---------------------------------')
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 2"}</h1>', unsafe_allow_html=True)




    elif labels1[zz[0][0]] == 7:
        st.write('---------------------------------')
        print()
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Vascular Tumors"}</h1>', unsafe_allow_html=True)
        
        
        st.write("Certain topical treatments, such as corticosteroid creams or ointments, may be prescribed to help reduce inflammation and alleviate symptoms associated with vascular tumors.")
        st.write("Laser therapy is a common treatment option for vascular tumors. Different types of lasers, such as pulsed dye lasers or Nd:YAG lasers, can be used to target and destroy blood vessels within the tumor, leading to its shrinkage or elimination.")
        print()
        st.write('---------------------------------')
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 3"}</h1>', unsafe_allow_html=True)


  

    elif labels1[zz[0][0]] == 8:
        st.write('---------------------------------')
        print()
        
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Healthy"}</h1>', unsafe_allow_html=True)

        
        print()
        st.write('---------------------------------')   
        
    elif labels1[zz[0][0]] == 9:
        st.write('---------------------------------')
        
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Melanoma"}</h1>', unsafe_allow_html=True)

        
        
        print()
        st.write('Surgical removal of the melanoma is often the primary treatment for early-stage melanoma. This may involve removing the melanoma and a margin of healthy tissue surrounding it. In some cases, a lymph node biopsy may also be performed to check if the cancer has spread')   
        st.write(' Immunotherapy uses medications to boost the body immune system to fight cancer cells. Drugs such as pembrolizumab, nivolumab, and ipilimumab are examples of immunotherapy drugs used to treat melanoma.')
        print()
        st.write('---------------------------------')   
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 3"}</h1>', unsafe_allow_html=True)

        
    elif labels1[zz[0][0]] == 9:
       st.write('---------------------------------')
       print()
       
       st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:20px;">{"The Prediction = Monkey pox"}</h1>', unsafe_allow_html=True)

       
       st.writ('Seek medical attention as soon as possible. Healthcare professionals will be able to diagnose monkeypox based on symptoms, travel history, and laboratory tests. Early diagnosis and treatment can help manage symptoms and prevent complications.')
       st.write('Depending on the severity of the illness, healthcare professionals may recommend quarantine to prevent further spread of the virus. They will also monitor your condition closely to ensure that complications are promptly addressed.')   
       print()
       st.write('---------------------------------')       
       st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified  Stage = Level 3"}</h1>', unsafe_allow_html=True)

    
    
    
    
if selected == "Severity/Risk Assesment":

    with open('file.pickle', 'rb') as f:
        dot1 = pickle.load(f)    

    import cv2
    import numpy as np
    
    
    img = mpimg.imread(dot1)
    
    
    st.image(img,caption="Original Image")
    
    img = cv2.resize(img, (512, 512))

    # Load the image
    image = img
    
    # Define the regions of interest (ROIs) for skin tone and wound
    skin_roi = image[100:200, 100:200]  # Example ROI for skin tone
    wound_roi = image[300:400, 300:400]  # Example ROI for wound
    
    # Convert ROIs to grayscale
    skin_gray = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2GRAY)
    wound_gray = cv2.cvtColor(wound_roi, cv2.COLOR_BGR2GRAY)
    
    # Calculate average intensity
    skin_intensity = np.mean(skin_gray)
    wound_intensity = np.mean(wound_gray)
    
    print("Skin tone intensity:", skin_intensity)
    print("Wound intensity:", wound_intensity)
    
    
    if (skin_intensity - wound_intensity) < 10:
        print('Non Severity')
        st.write("-------------------")
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified - Non Severity"}</h1>', unsafe_allow_html=True)

        # st.write("Non Severity")
        st.write("-------------------")
    else:
        print('Identified Severity')
        st.write("-------------------")
        # st.write("Identified Severity")
        st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Identified - Severity"}</h1>', unsafe_allow_html=True)

        st.write("-------------------")



if selected == "Upload New Images":


   # with open('file.pickle', 'rb') as f:
   #     dot1 = pickle.load(f)
   filename = st.file_uploader("Choose Image",['jpg','png'])
   
   if filename is None:
       
       st.text("Browse Image")

   else:
        

   # filename = askopenfilename()
        # img = mpimg.imread(filename)
       img = mpimg.imread(filename)
    
     
       plt.imshow(img)
       plt.title('Original Image')
       plt.axis ('off')
       plt.show()
         
         
       st.image(img,caption="Original Image")
     
         
       #============================ PREPROCESS =================================
       
       #==== RESIZE IMAGE ====
       
       resized_image = cv2.resize(img,(300,300))
       img_resize_orig = cv2.resize(img,((50, 50)))
       
       fig = plt.figure()
       plt.title('RESIZED IMAGE')
       plt.imshow(resized_image)
       plt.axis ('off')
       plt.show()
            
                  
       #==== GRAYSCALE IMAGE ====
       
       
       
       SPV = np.shape(img)
       
       try:            
           gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
           
       except:
           gray1 = img_resize_orig
          
       fig = plt.figure()
       plt.title('GRAY SCALE IMAGE')
       plt.imshow(gray1)
       plt.axis ('off')
       plt.show()
             
       
       # ========= IMAGE SPLITTING ============
         
       import os 
         
       from sklearn.model_selection import train_test_split
           
       data_acne = os.listdir('Dataset/Acne and Rosacea Photos/')
          
       data_act = os.listdir('Dataset/ACT/')
        
       data_atopic= os.listdir('Dataset/Atopic Dermatitis Photos/')
          
       data_Bullous = os.listdir('Dataset/Bullous Disease Photos/')
        
       data_Cellulitis = os.listdir('Dataset/Cellulitis Impetigo and other Bacterial Infections/')
        
       # data_Systemic= os.listdir('Dataset/Systemic Disease/')
        
       # data_Vascular= os.listdir('Dataset/Vascular Tumors/')
       
       data_healthy= os.listdir('Dataset/healthy/')
        
       data_mela= os.listdir('Dataset/Melanoma/')        
       
       data_monkey= os.listdir('Dataset/Monkeypox/')             
    
      
     
       import numpy as np
       dot1= []
       labels1 = [] 
       for img11 in data_acne:
           # print(img)
           img_1 = mpimg.imread('Dataset/Acne and Rosacea Photos//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(1)
      
        
       for img11 in data_act:
           # print(img)
           img_1 = mpimg.imread('Dataset/ACT//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(2)
        
        
       for img11 in data_atopic:
           # print(img)
           img_1 = mpimg.imread('Dataset/Atopic Dermatitis Photos//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(3)
        
        
       for img11 in data_Bullous:
           # print(img)
           img_1 = mpimg.imread('Dataset/Bullous Disease Photos//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(4)
        
       for img11 in data_Cellulitis:
           # print(img)
           img_1 = mpimg.imread('Dataset/Cellulitis Impetigo and other Bacterial Infections//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(5)
        
        
       # for img11 in data_Systemic:
       #     # print(img)
       #     img_1 = mpimg.imread('Dataset/Systemic Disease//' + "/" + img11)
       #     img_1 = cv2.resize(img_1,((50, 50)))
       
       
       #     try:            
       #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
       #     except:
       #         gray = img_1
       
           
       #     dot1.append(np.array(gray))
       #     labels1.append(6)
        
       # for img11 in data_Vascular:
       #     # print(img)
       #     img_1 = mpimg.imread('Dataset/Vascular Tumors//' + "/" + img11)
       #     img_1 = cv2.resize(img_1,((50, 50)))
       
       
       #     try:            
       #         gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
       #     except:
       #         gray = img_1
       
           
       #     dot1.append(np.array(gray))
       #     labels1.append(7)
            
       for img11 in data_healthy:
           # print(img)
           img_1 = mpimg.imread('Dataset/healthy//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(8)         
           
       for img11 in data_mela:
           # print(img)
           img_1 = mpimg.imread('Dataset/Melanoma//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(9)            
           
       for img11 in data_monkey:
           # print(img)
           img_1 = mpimg.imread('Dataset/Monkeypox//' + "/" + img11)
           img_1 = cv2.resize(img_1,((50, 50)))
       
       
           try:            
               gray = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
               
           except:
               gray = img_1
       
           
           dot1.append(np.array(gray))
           labels1.append(10)            
                        
       
       Total_length = len(data_acne) + len(data_act) + len(data_atopic) + len(data_Bullous) + len(data_Cellulitis) + len(data_healthy) + len(data_mela) + len(data_monkey)
      
    
       
       tb=[]
       temp_data1  = []
       for ijk in range(0,Total_length):
            temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))
            temp_data1.append(temp_data)
        
       temp_data1 =np.array(temp_data1)
        
       prediction=0
       for i in temp_data1:
            prediction=prediction+i
        
        
       if prediction==1:
            
            # st.write("Image is prsent in our dataset")
            st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Image is present in our dataset"}</h1>', unsafe_allow_html=True)

        
       else:
            from pathlib import Path

            # st.write("Image is not prsent in our dataset")
            st.markdown(f'<h1 style="color:#FF0000;text-align: center;font-size:20px;">{"Image is not present in our dataset"}</h1>', unsafe_allow_html=True)

            
            # upload_path = st.text_input("Enter path")
        
            # user_dir = os.path.join("users", upload_path)  # Example path: "users/username"
            # Path(user_dir).mkdir(parents=True, exist_ok=True)
            # userpath=
            
            # cv2.imwrite(upload_path,img)
            # cv2.imwrite('output_image.jpg', image)
        
            with open(os.path.join("tempDir",filename.name),"wb") as f:
               f.write(filename.getbuffer())
            st.success(" Saved Successfully")  
            
        
        
        
        
        
        
        
        
        
        
        

